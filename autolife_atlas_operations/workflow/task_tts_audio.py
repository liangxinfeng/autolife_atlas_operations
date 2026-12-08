"""机身扬声器输出，通过本机音频服务按设备播放。"""
from pathlib import Path
import json,os,re,shutil,subprocess
AppError = ValueError


def resolve_audio_device(configured='auto',asound=Path('/proc/asound')):
    value=str(configured).strip()
    if value and value!='auto':return value
    candidates=set()
    try:
        for line in (asound/'pcm').read_text().splitlines():
            # HDMI通常是显示器音频；不把它猜作机身扬声器。
            if 'playback' not in line.lower() or 'hdmi' in line.lower():continue
            match=re.match(r'^(\d+)-\d+:',line)
            if match:
                card=(asound/('card'+str(int(match[1])))/'id').read_text().strip()
                if re.fullmatch(r'[A-Za-z0-9_]+',card):candidates.add('sysdefault:CARD='+card)
    except OSError as exc:raise AppError('无法读取机载声音设备：'+str(exc)) from exc
    if len(candidates)!=1:
        raise AppError('未发现唯一机载扬声器，请在TTS参数audio_device中指定设备；发现：'+(', '.join(sorted(candidates)) or '无'))
    return next(iter(candidates))


def physical_sink(sinks):
    candidates=[]
    for sink in sinks:
        props=sink.get('properties',{})
        name=sink.get('name','')
        if not name.startswith('alsa_output.') or 'alsa.card' not in props or 'hdmi' in name.lower():
            continue
        candidates.append(name)
    analogue=[name for name in candidates if 'analog' in name]
    preferred=analogue or candidates
    return preferred[0] if len(preferred)==1 else None


def playback_command(path,configured='auto',asound=Path('/proc/asound')):
    """Only a named local hardware output can receive automatic announcements."""
    value=str(configured).strip()
    env=dict(os.environ)
    if value in ('','auto'):
        runtime=Path('/run/user')/str(os.getuid())
        socket=runtime/'pulse/native'
        if socket.is_socket() and shutil.which('paplay') and shutil.which('pactl'):
            env.update(XDG_RUNTIME_DIR=str(runtime),PULSE_SERVER='unix:'+str(socket))
            env.pop('PULSE_SINK',None)
            try:
                reply=subprocess.run(['pactl','-f','json','list','sinks'],env=env,capture_output=True,text=True,timeout=2,check=True)
                target=physical_sink(json.loads(reply.stdout))
            except (OSError,subprocess.SubprocessError,ValueError):
                target=None
            if target:
                return ['paplay','--device='+target,'--volume=65536',str(path)],env
    return ['aplay','-q','-D',resolve_audio_device(value,asound),str(path)],env
