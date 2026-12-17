"""Observe an interaction request without sharing its settings with other vision jobs."""
from contextvars import ContextVar
from dataclasses import dataclass
import json
import time
import uuid

from ..bundle_layout import location

active = ContextVar('atlas_interaction_inspection', default=None)
FIELDS = ('semantic', 'text', 'vision', 'review')


def settings_path(root):
    return location(root, 'data/interaction_prompts.json')


def read_settings(root):
    try:
        value = json.loads(settings_path(root).read_text('utf8'))
    except FileNotFoundError:
        return {}
    if not isinstance(value, dict) or any(not isinstance(value.get(k, ''), str) for k in FIELDS):
        raise ValueError('物体交互提示词配置无效')
    return {k: value[k] for k in FIELDS if value.get(k)}


@dataclass
class Inspection:
    root: object
    request: object
    report: object
    review: bool = False
    model_name: object = None
    step: str = ''
    phase: int = 0

    def event(self, kind, **values):
        self.report(dict(kind=kind, request=self.request, step=self.step, phase=self.phase, **values))

    def settings(self):
        try:
            return read_settings(self.root)
        except (OSError, ValueError) as exc:
            self.event('notice', title='提示词读取失败，使用内置值', detail=str(exc))
            return {}


def stream_reply(endpoint, req, timeout, report):
    """Read public answer text only. Issue one POST even if the stream is interrupted."""
    import requests
    parts = []
    pending = []
    finish = None
    last = time.monotonic()

    def flush():
        if pending:
            report('delta', text=''.join(pending))
            pending.clear()

    try:
        with requests.post(endpoint, json=dict(req, stream=True), timeout=timeout, stream=True) as res:
            res.raise_for_status()
            if 'text/event-stream' not in res.headers.get('Content-Type', '').lower():
                choice = res.json()['choices'][0]
                text = choice['message'].get('content') or ''
                report('delta', text=text)
                finish = choice.get('finish_reason')
                parts.append(text)
            else:
                for line in res.iter_lines(chunk_size=256):
                    if not line.startswith(b'data:'):
                        continue
                    data = line[5:].strip()
                    if data == b'[DONE]':
                        break
                    packet = json.loads(data)
                    if packet.get('error'):
                        raise ValueError(str(packet['error']))
                    for choice in packet.get('choices', []):
                        if choice.get('index', 0) != 0:
                            continue
                        text = (choice.get('delta') or {}).get('content')
                        if isinstance(text, str) and text:
                            parts.append(text)
                            pending.append(text)
                            if len(parts) == 1 or time.monotonic() - last >= .10:
                                flush()
                                last = time.monotonic()
                        finish = choice.get('finish_reason') or finish
        if not finish:
            raise ValueError('模型输出连接已结束，但未收到结束原因')
    except Exception as exc:
        flush()
        report('end', finish='失败', error=str(exc))
        raise
    flush()
    report('end', finish=finish)
    return ''.join(parts), finish


def traced_reply(ctx, endpoint, prompt, content, req, timeout, reference, schema):
    from .task_semantics import LANGUAGE_PROMPT
    overrides = ctx.settings()
    stage = 'review' if ctx.review else 'vision' if content is not None else 'text'
    if stage == 'text' and prompt.startswith(LANGUAGE_PROMPT):
        prompt = overrides.get('semantic', LANGUAGE_PROMPT) + prompt[len(LANGUAGE_PROMPT):]
        stage = 'semantic'
    extra = overrides.get('text' if stage == 'semantic' else stage, '').strip()
    if extra:
        prompt += '\n\n补充要求：\n' + extra
    req['messages'][0]['content'][-1]['text'] = prompt
    call = uuid.uuid4().hex
    def report(kind, **values):
        ctx.event(kind, call=call, **values)
    title='接触部位复核' if set((schema or {}).get('properties',{}))=={'部件'} else None
    report('begin', title=title, model=ctx.model_name() if callable(ctx.model_name) else ctx.model_name, stage=stage, prompt=prompt, images=int(content is not None)+int(reference is not None),
           schema=schema, max_tokens=req['max_tokens'])
    return stream_reply(endpoint.rstrip('/')+'/v1/chat/completions', req, timeout, report)


def handoff(kind, data):
    """Keep the planning contract legible without forwarding images or dense joint samples."""
    fields = {
        'interaction_program': ('transfer_plan',),
        'interaction_planned': ('item_name','container_name','arm','target_reference','instruction','seconds','source_container_checked'),
        'scene': ('items',),
        'planned': ('plan_id','arm','target','center','target_offset_torso_mm','grip_command','start_mode','target_reference','orientation_mode','approach_pitch_deg','source_container_checked'),
        'interaction_empty': ('text','reason','already_inside','reobserve'),
        'interaction_skipped': ('text','reason','no_available_hand'),
        'error': ('text',),
        'needs_reposition': ('text','reason'),
    }
    if kind not in fields:
        return None
    result = {k:data[k] for k in fields[kind] if k in data}
    if data.get('grip_hint'):
        hint=data['grip_hint']
        source='局部凸起' if hint.get('raised') else ('整体轮廓' if hint['weight'] else '常规候选')
        result['夹取建议']=dict(物姿=hint['code'],取向依据=source,
                              候选偏航角=hint['yaw'] if hint['weight'] else None,方向权重=round(hint['weight'],2))
        if hint.get('direction'):result['夹取建议']['Qwen合爪方向']=hint['direction']
    if data.get('grip_shift_mm') is not None:result['抓点微调毫米XYZ']=data['grip_shift_mm']
    if data.get('grip_pitch_deg') is not None:result['实际规划俯仰角']=data['grip_pitch_deg']
    if data.get('grip_yaw_deg') is not None:result['实际规划偏航角']=data['grip_yaw_deg']
    if data.get('release_turn_deg'):result['转运偏航变化度']=data['release_turn_deg']
    if kind == 'scene':
        result['items'] = [{k:i[k] for k in ('id','name','box') if k in i} for i in result.get('items', [])]
    if kind == 'interaction_planned':
        record = data.get('record', {})
        result['keyframes'] = [{'transition_sec':frame.get('transition_sec'),'hold_sec':frame.get('hold_sec'),
                                'joints_deg':frame.get('joints_deg',{})} for frame in record.get('keyframes',[])]
        result['speed_percent'] = record.get('speed_percent')
    return result

