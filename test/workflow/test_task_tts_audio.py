"""Audio transport selection; all subprocesses and device data are fake."""
import io
import json
from pathlib import Path
import subprocess
import sys
import wave
import pytest
from autolife_atlas_operations import task_tts_audio as audio,task_tts_worker as worker


def alsa_cards(tmp_path):
    (tmp_path/'card1').mkdir();(tmp_path/'card1/id').write_text('PCH')
    (tmp_path/'pcm').write_text('01-00: ALC Analog : playback 1 : capture 1\n00-03: HDMI : playback 1\n')
    return tmp_path


def test_explicit_device_wins_without_probing_desktop(monkeypatch,tmp_path):
    monkeypatch.setattr(audio.subprocess,'run',lambda *a,**k:pytest.fail('explicit device must not probe'))
    command,env=audio.playback_command('voice.wav','plughw:CARD=External,DEV=0',tmp_path)
    assert command==['aplay','-q','-D','plughw:CARD=External,DEV=0','voice.wav']


def test_auto_selects_local_analogue_only(monkeypatch,tmp_path):
    monkeypatch.setattr(Path,'is_socket',lambda path:True)
    monkeypatch.setenv('PULSE_SERVER','tcp:remote')
    monkeypatch.setenv('PULSE_SINK','nx_voice_out')
    monkeypatch.setattr(audio.shutil,'which',lambda name:name)
    outputs=[dict(name='nx_voice_out',properties={}),
             dict(name='alsa_output.card.hdmi-stereo',properties={'alsa.card':'0'}),
             dict(name='alsa_output.card.analog-stereo',properties={'alsa.card':'1'})]
    def query(args,**kwargs):
        assert args==['pactl','-f','json','list','sinks']
        return subprocess.CompletedProcess(args,0,stdout=json.dumps(outputs))
    monkeypatch.setattr(audio.subprocess,'run',query)
    cmd,env=audio.playback_command('voice.wav',asound=tmp_path)
    assert cmd==['paplay','--device=alsa_output.card.analog-stereo','--volume=65536','voice.wav']
    assert env['PULSE_SERVER'].startswith('unix:/run/user/') and 'PULSE_SINK' not in env


def test_ambiguous_desktop_or_no_server_uses_board_alsa(monkeypatch,tmp_path):
    assert audio.physical_sink([dict(name='nx_voice_out',properties={})]) is None
    monkeypatch.setattr(Path,'is_socket',lambda path:False)
    cmd,_=audio.playback_command('voice.wav',asound=alsa_cards(tmp_path))
    assert cmd==['aplay','-q','-D','sysdefault:CARD=PCH','voice.wav']


@pytest.mark.parametrize('failed',[False,True])
def test_worker_uses_selected_desktop_route_once_and_does_not_retry_raw_device(monkeypatch,tmp_path,capsys,failed):
    target=tmp_path/'data/voices'/(worker.cache_key('音频路由')+'.wav');target.parent.mkdir(parents=True)
    with wave.open(str(target),'wb') as stream:
        stream.setnchannels(1);stream.setsampwidth(2);stream.setframerate(16000)
        stream.writeframes(b'\x64\x00\x9c\xff'*800)
    monkeypatch.setattr(sys,'argv',['tts','--root',str(tmp_path)])
    monkeypatch.setattr(sys,'stdin',io.StringIO(json.dumps(dict(text='音频路由'))))
    monkeypatch.setitem(sys.modules,'task_tts_audio',audio)
    monkeypatch.setattr(audio,'playback_command',lambda *a:(['paplay',str(target)],{'XDG_RUNTIME_DIR':'/runtime'}))
    calls=[]
    def playback(command,**kwargs):
        calls.append(command)
        assert len(kwargs['pass_fds'])==1
        assert kwargs['env']=={'XDG_RUNTIME_DIR':'/runtime'} and kwargs['check']
        if failed:raise subprocess.CalledProcessError(1,command)
        return subprocess.CompletedProcess(command,0)
    monkeypatch.setattr(worker.subprocess,'run',playback)
    if failed:
        with pytest.raises(subprocess.CalledProcessError):worker.main()
        assert not capsys.readouterr().out
    else:
        worker.main();result=json.loads(capsys.readouterr().out)
        assert result['playback']=='paplay' and result['cache_hit']
    assert calls==[['paplay',str(target)]]


def test_cleanup_speech_is_bounded_and_never_preempts_custom_audio(monkeypatch,tmp_path):
    from PyQt5.QtCore import QObject
    from unittest.mock import Mock
    from autolife_atlas_operations import task_speech as voice
    root=QObject();root.root=tmp_path
    model=tmp_path/'models/task_tts/models/hifigan_v2.onnx';model.parent.mkdir(parents=True);model.touch()
    player=voice.TaskSpeech(root)
    clock=[10.];monkeypatch.setattr(voice.time,'monotonic',lambda:clock[0]);player.start=Mock()
    player.announce('step-a','scan');player.announce('step-a','scan')
    clock[0]=12.;player.announce('step-a','move')
    assert player.start.call_count==1
    clock[0]=18.;player.announce('step-a','empty')
    player.start.assert_called_with('cleanup-cue',voice.CLEANUP_LINES['empty'])
    player.proc=object();player.token='custom';player.stop=Mock()
    clock[0]=30.;player.announce('step-b','scan');player.stop_announcement()
    assert player.start.call_count==2 and not player.stop.called
    player.token='cleanup-cue';player.stop_announcement();player.stop.assert_called_once()


def test_cleanup_cue_failure_does_not_stop_task(monkeypatch,tmp_path):
    from PyQt5.QtCore import QObject
    from unittest.mock import Mock
    from autolife_atlas_operations.task_speech import TaskSpeech
    root=QObject();root.root=tmp_path
    model=tmp_path/'models/task_tts/models/hifigan_v2.onnx';model.parent.mkdir(parents=True);model.touch()
    player=TaskSpeech(root);player.start=Mock(side_effect=OSError('no speaker'))
    player.announce('step','move')
    player.announce('step','move')
    assert player.start.call_count==1


def test_result_queue_waits_for_previous_audio_and_deduplicates(monkeypatch):
    from PyQt5.QtCore import QObject
    from autolife_atlas_operations.task_speech import ResultSpeech
    owner=QObject()
    player=ResultSpeech(owner)
    calls=[]
    def play(receipt,text):
        calls.append(text)
        player.proc=object()
    monkeypatch.setattr(player,'start',play)
    player.enqueue('pick-1','第一件')
    player.enqueue('pick-1','第一件')
    player.enqueue('pick-2','第二件')
    player.enqueue('task','任务完成')
    assert calls==['第一件']
    player.proc=None
    player.completed.emit('pick-1',True,'')
    assert calls==['第一件','第二件']
    player.proc=None
    player.completed.emit('pick-2',False,'仿真播放失败')
    assert calls==['第一件','第二件','任务完成']
    player.enqueue('queued','取消后不播')
    player.proc=None
    player.clear()
    assert not player.pending
