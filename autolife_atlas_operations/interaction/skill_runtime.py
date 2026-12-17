"""Compile one requested effect into existing Atlas skills. No robot or model ownership."""
from dataclasses import dataclass
from .inspection import active


@dataclass(frozen=True)
class Skill:
    release: str | None
    tools: tuple[str, ...]


# A grasp and its release are always planned together, before any dispatch.
_GRASP = ('定位', '分割与测量', '试算', '夹取')
SKILLS = {
    'held': Skill(None, _GRASP + ('持物收回',)),
    'inside': Skill('opening', _GRASP + ('提离', '转运', '入容器', '退出')),
    'on': Skill('surface', _GRASP + ('提离', '转运', '放上支撑面', '退出')),
}


def resolve(phase, frame, camera, base, perception, cfg, cmd):
    """Refresh only the active step. References come from the workflow's actual receipts."""
    from .instance_binding import bind_scene
    from .transfer_request import next_pickup, remember
    from .contact_region import locate
    skill = SKILLS[phase['goal']]
    if phase.get('refs'):
        phase = bind_scene(perception.qwen, phase, cmd.get('receivers', {}), frame, camera, base)
    ctx = active.get()
    if ctx:
        ctx.event('handoff', title='交互技能', detail=dict(阶段=phase['select'], 工具=list(skill.tools),
                  画面=frame.get('frame_id'), 执行手=phase.get('arm', '自动')))
    if skill.release is None:
        import numpy as np
        item = locate(perception, frame, phase, camera, cfg)
        h, w = frame['depth'].shape
        anchor = remember(np.asarray(item['box']) / [w, h, w, h], frame, camera, cfg)
        item.update(interaction_goal={k:v for k,v in phase.items() if k != 'bound_boxes'},
                    interaction_anchor=dict(anchor, base_anchor=base))
        return phase, item, anchor, None
    if cmd.get('deferred'):
        # Reserve uncertain sources without making the first batch scan identical to its audit.
        phase = dict(phase, deferred=cmd['deferred'], broad_retry=bool(cmd.get('broad_retry') or phase['count']))
    candidate, anchor, note = next_pickup(perception, frame, camera, cfg, cmd['instruction'],
                                          phase, cmd['visited'], cmd.get('pending_items'))
    if candidate is not None:
        candidate['surface_release'] = skill.release == 'surface'
    return phase, candidate, anchor, note
