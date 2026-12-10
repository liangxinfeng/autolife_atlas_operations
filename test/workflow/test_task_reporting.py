import json
import os
import ssl
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from autolife_atlas_operations import task_status as state
from autolife_atlas_operations.task_reporting import Journal, ReportingStore, post
from autolife_atlas_operations.task_runtime import TaskRuntime
from test.workflow.test_task_combinations import window, qt


def sample(task='one'):
    return TaskRuntime({'steps':[{'kind':'cleanup','target':'清理','tables':['B']},{'kind':'dispose','bin_waypoint':'桶'}]},
                       task_id=task,metadata={'report_name':'清理','report_facts':{},'automatic':{'mode':'loop','limit':2}})


def rows(db):
    with db.connect() as conn:
        return [(json.loads(body),seq,pending) for body,seq,pending in conn.execute('select body,seq,pending from tasks order by task')]


@pytest.mark.parametrize('product',['篮子',{'name':'篮子'}])
def test_interaction_receipt_live_and_after_restart(tmp_path,product):
    cursor=TaskRuntime({'steps':[{'kind':'interact','target':'夹住篮沿收回'}]})
    result=dict(status='completed',arm='right',plan_id='basket',product=product)
    for _ in range(2):state.pick(cursor,result,{})
    (tmp_path/'held_object.json').write_text(json.dumps(result))
    expected=state.hand('holding','篮子')
    assert cursor.metadata['report_facts']['hands']['right']==expected
    assert state.initial_hands(tmp_path)['right']==expected


def test_counts_handoff_and_cycle():
    c=sample()
    c.metadata.update(report_arm='left',report_step=c.step_id)
    for _ in range(2):
        state.pick(c,{'arm':'left','plan_id':'a'},{'name':'白色纸团','cleanup':{'kind':'纸团'}})
    state.pick(c,{'arm':'right','plan_id':'b'},{'name':'纸杯','cleanup':{'kind':'纸杯'}})
    c.dispatch('operation_dock')
    s=state.snapshot(c.snapshot(),'348')
    assert s['step']==dict(number=1,type='cleanup',phase='adjusting_base',target='B',arm='left')
    assert s['robot_id']=='348' and s['cleanup']=={'total':2,'by_type':{'纸团':1,'纸杯':1}}
    assert s['hands']['left']==state.hand('holding','白色纸团')
    c.complete(c.token)
    state.release(c,'left')
    c.metadata['disposal']=dict(step_id=c.step_id,arm='right',slot=1)
    c.dispatch('dispose_action')
    s=state.snapshot(c.snapshot(),'348')
    assert s['step']['phase']=='handoff' and s['step']['arm']=='both'
    assert s['hands']['left']==state.hand('empty') and s['hands']['right']==state.hand('holding','纸杯')
    state.release(c,'right');c.complete(c.token)
    s=state.snapshot(c.snapshot(),'348')
    assert s['step'] is None and s['status']=='running' and s['round']==1
    c.cycle_index=1
    assert state.snapshot(c.snapshot(),'348')['status']=='completed'


def test_inflight_ack_restart_and_two_jobs(tmp_path):
    c=sample()
    j=Journal(tmp_path/'status.db','343')
    assert j.record(c.snapshot(),True)
    first=j.next_due()
    assert not j.record(c.snapshot(),True)
    c.cancel('结束');j.record(c.snapshot(),True)
    j.acknowledge(first)
    j.record(sample('two').snapshot(),True)
    restarted=Journal(j.path,'343')
    event=restarted.next_due()
    assert (event['seq'],event['status'])==(2,'cancelled')
    restarted.retry_later(event)
    assert restarted.next_due()['task_id']=='two'
    restarted.acknowledge(event)
    assert rows(restarted)[0][2]==0
    assert Journal(j.path,'367').next_due() is None


def test_qt_normal_entry_reports_navigation(window):
    w=window
    w.workflow.start({'steps':[{'kind':'navigate','target':'货架'}]},confirmed=True,task_name='送货')
    j=w.workflow.store.journal
    body,seq,pending=rows(j)[0]
    assert body['task_name']=='送货' and body['step']['phase']=='navigating' and pending==0
    f=w.workflow
    f.navigation_done(dict(success=True,map='map',run_id=f.cursor.run_id,leg=f.cursor.token))
    body,last,_=rows(j)[0]
    assert body['status']=='completed' and body['step'] is None and last>seq


@pytest.mark.parametrize('incoming,stock,loop,expected,actual',[
    (0,3,True,['A','桶','A','桶','B','桶'],4),
    (1,1,False,['A','桶'],1),
    (2,1,False,['桶'],0),
])
def test_real_editor_cleanup_and_bin_snapshots(window,qt,monkeypatch,incoming,stock,loop,expected,actual):
    from test.workflow.test_dual_cleanup import test_two_hands_table_to_bin
    journal=window.workflow.store.journal
    updates=[]
    original=journal.record
    def record(saved,enabled):
        changed=original(saved,enabled)
        if changed:updates.append(state.snapshot(saved,journal.robot_id))
        return changed
    monkeypatch.setattr(journal,'record',record)
    test_two_hands_table_to_bin(window,qt,monkeypatch,'left',stock,loop,False,expected,incoming)
    assert updates[-1]['status']=='completed' and updates[-1]['step'] is None
    assert sum(v['status']=='completed' for v in updates)==1
    assert updates[-1]['cleanup']['total']==actual
    assert updates[-1]['hands']=={s:state.hand('empty') for s in state.SIDES}
    assert any(v['step'] and v['step']['phase']=='handoff' for v in updates)
    for v in updates:
        assert v['cleanup']['total']==sum(v['cleanup']['by_type'].values())


def test_projection_failure_does_not_interrupt_local_task(tmp_path,monkeypatch):
    monkeypatch.setenv('XDG_CONFIG_HOME',str(tmp_path))
    store=ReportingStore(tmp_path/'task_runtime.json',{'robot_id':367})
    monkeypatch.setattr(store.journal,'record',lambda *args: (_ for _ in ()).throw(OSError('report storage unavailable')))
    task=sample();task.store=store
    task.cancel('用户取消')
    assert store.read()['state']=='cancelled'


def test_restart_pausing_and_new_round(tmp_path):
    c=sample()
    c.store=ReportingStore(tmp_path/'task_runtime.json',{'robot_id':343})
    c.metadata['failed_phase']='vision_ready'
    c.wait('等待相机',await_input=True)
    assert state.snapshot(c.snapshot(),'343')['reason']==dict(code='VISION_UNAVAILABLE',message='等待相机',recovery='automatic')
    restored=TaskRuntime.restore(c.store)
    assert state.snapshot(restored.snapshot(),'343')['reason']['recovery']=='operator'
    restored.retry(confirmed=True)
    restored.pause()
    assert state.snapshot(restored.snapshot(),'343')['status']=='paused'
    restored.unpause()
    assert state.snapshot(restored.snapshot(),'343')['reason'] is None
    saved=restored.snapshot()
    saved.update(state='waiting',cycle_index=1,phase='cycle_interval')
    assert state.snapshot(saved,'343')['round']==1
    saved['metadata']['report_interval_paused']=True
    assert state.snapshot(saved,'343')['status']=='paused'


def test_real_https_post_and_retry(tmp_path,monkeypatch):
    monkeypatch.delenv('ROBOT_ID',raising=False)
    monkeypatch.setenv('XDG_CONFIG_HOME',str(tmp_path))
    config=tmp_path/'autolife';config.mkdir()
    cert=tmp_path/'cert';key=tmp_path/'key'
    subprocess.run(['openssl','req','-x509','-nodes','-newkey','rsa:2048','-days','1','-subj','/CN=localhost',
                    '-addext','subjectAltName=DNS:localhost','-keyout',str(key),'-out',str(cert)],
                   check=True,capture_output=True,env={k:v for k,v in os.environ.items() if k not in ('LD_LIBRARY_PATH','OPENSSL_MODULES','OPENSSL_CONF')})
    monkeypatch.setenv('SSL_CERT_FILE',str(cert))
    calls=[];released=threading.Event();done=threading.Event()
    class Receiver(BaseHTTPRequestHandler):
        def do_POST(self):
            calls.append((self.path,self.headers['Authorization'],json.loads(self.rfile.read(int(self.headers['Content-Length'])))))
            if len(calls)==1:released.wait(3)
            self.send_response(503 if len(calls)==1 else 204);self.end_headers()
            if len(calls)>1:done.set()
        def log_message(self,*args):pass
    server=ThreadingHTTPServer(('127.0.0.1',0),Receiver)
    ctx=ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER);ctx.load_cert_chain(cert,key)
    server.socket=ctx.wrap_socket(server.socket,server_side=True)
    server_thread=threading.Thread(target=server.serve_forever,daemon=True);server_thread.start()
    url=f'https://localhost:{server.server_port}/tasks'
    (config/'task_reporting.json').write_text(json.dumps({'enabled':True,'report_url':url}))
    (config/'task_reporting.token').write_text('test-only')
    store=ReportingStore(tmp_path/'task_runtime.json',{'robot_id':367})
    try:
        c=sample();c.store=store;c.persist()
        deadline=time.monotonic()+4
        while not calls and time.monotonic()<deadline:time.sleep(.02)
        assert calls
        c.cancel('取消');released.set()
        assert done.wait(8)
        assert len(calls)==2 and calls[-1][:2]==('/tasks','Bearer test-only')
        assert calls[-1][2]['robot_id']=='367' and calls[-1][2]['status']=='cancelled'
        assert calls[-1][2]['seq']>calls[0][2]['seq']
        with pytest.raises(ValueError):post('http://localhost', 'test-only',{})
    finally:
        released.set();store.close();store.sender.join(6);server.shutdown();server.server_close()
