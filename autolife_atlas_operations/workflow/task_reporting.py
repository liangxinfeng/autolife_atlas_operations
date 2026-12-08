"""Local status journal and optional outbound HTTPS transport. No robot commands."""
import datetime as dt
import http.client
import json
import logging
import os
from pathlib import Path
import sqlite3
import threading
import time
from urllib.parse import urlsplit

from .task_runtime import TaskStore
from .task_status import snapshot

log=logging.getLogger(__name__)


class Journal:
    def __init__(self, path, robot_id):
        self.path=path
        self.robot_id=robot_id
        path.parent.mkdir(parents=True,exist_ok=True)
        with self.connect() as db:
            db.execute('CREATE TABLE IF NOT EXISTS tasks (robot TEXT, task TEXT, seq INTEGER, body TEXT, stamp TEXT, pending INTEGER, due REAL, failures INTEGER, PRIMARY KEY(robot,task))')

    def connect(self):
        return sqlite3.connect(self.path,timeout=.3)

    def record(self, saved, enabled):
        body=json.dumps(snapshot(saved,self.robot_id),sort_keys=True,ensure_ascii=False,allow_nan=False)
        key=self.robot_id,saved['task_id']
        with self.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            row=db.execute('SELECT seq,body FROM tasks WHERE robot=? AND task=?',key).fetchone()
            if row and row[1]==body:return False
            seq=row[0]+1 if row else 1
            stamp=dt.datetime.fromtimestamp(saved['updated_at'],dt.timezone.utc).astimezone().isoformat(timespec='milliseconds')
            db.execute('INSERT INTO tasks VALUES(?,?,?,?,?,?,0,0) ON CONFLICT(robot,task) DO UPDATE SET seq=excluded.seq,body=excluded.body,stamp=excluded.stamp,pending=excluded.pending',
                       (*key,seq,body,stamp,int(enabled)))
        return True

    def next_due(self):
        with self.connect() as db:
            row=db.execute('SELECT body,seq,stamp FROM tasks WHERE robot=? AND pending=1 AND due<=? ORDER BY due,stamp LIMIT 1',
                           (self.robot_id,time.time())).fetchone()
        if row:return dict(json.loads(row[0]),seq=row[1],updated_at=row[2])

    def acknowledge(self, event):
        with self.connect() as db:
            db.execute('UPDATE tasks SET pending=0,due=0,failures=0 WHERE robot=? AND task=? AND seq=?',
                       (self.robot_id,event['task_id'],event['seq']))

    def retry_later(self, event):
        with self.connect() as db:
            db.execute('UPDATE tasks SET due=?+MIN(300,2*(1 << MIN(failures,8))),failures=MIN(failures+1,9) WHERE robot=? AND task=? AND pending=1',
                       (time.time(),self.robot_id,event['task_id']))


def post(url, token, event):
    dest=urlsplit(url)
    if dest.scheme!='https' or not dest.hostname or dest.username or dest.password or dest.fragment:
        raise ValueError('report_url 需要 HTTPS 接收地址')
    if not token or '\r' in token or '\n' in token:raise ValueError('设备令牌无效')
    conn=http.client.HTTPSConnection(dest.hostname,dest.port,timeout=5)
    try:
        path=dest.path or '/'
        if dest.query:path+='?'+dest.query
        conn.request('POST',path,body=json.dumps(event,ensure_ascii=False).encode(),
                     headers={'Content-Type':'application/json','Authorization':'Bearer '+token})
        status=conn.getresponse().status
        if status!=204:raise OSError(f'接收端返回 HTTP {status}')
    finally:conn.close()


class Sender(threading.Thread):
    def __init__(self, journal, url, token_file):
        super().__init__(name='task-status-sender',daemon=True)
        self.journal=journal
        self.url=url
        self.token_file=token_file
        self.signal=threading.Event()
        self.stopping=threading.Event()

    def stop(self):
        self.stopping.set()
        self.signal.set()

    def run(self):
        while not self.stopping.is_set():
            try:
                event=self.journal.next_due()
                if event:
                    try:post(self.url,self.token_file.read_text().strip(),event)
                    except (OSError,ValueError,http.client.HTTPException) as exc:
                        self.journal.retry_later(event)
                        log.warning('作业状态待补传 (%s): %s',event['task_id'],type(exc).__name__ if not str(exc).startswith('接收端返回 HTTP') else str(exc))
                    else:self.journal.acknowledge(event)
                    continue
            except Exception:
                log.exception('作业状态发送器读写失败')
            self.signal.wait(1)
            self.signal.clear()


class ReportingStore(TaskStore):
    """The control checkpoint always commits first, independently of reporting."""
    def __init__(self,path,cfg):
        super().__init__(path)
        self.journal=None
        self.sender=None
        self.enabled=False
        try:
            from .runtime_identity import identity
            robot=identity(cfg).robot_id
            config_dir=Path(os.environ.get('XDG_CONFIG_HOME') or Path.home()/'.config')/'autolife'
            config_file=config_dir/'task_reporting.json'
            config=json.loads(config_file.read_text()) if config_file.exists() else {}
            self.enabled=config.get('enabled') is True
            self.journal=Journal(path.parent/'task_reporting'/'status.sqlite3',robot)
            if self.enabled:
                url=config['report_url']
                file=Path(config.get('device_token_file') or config_dir/'task_reporting.token').expanduser()
                if not file.is_absolute():file=config_dir/file
                self.sender=Sender(self.journal,url,file)
            saved=self.read()
            if saved:self.project(saved)
            if self.sender:self.sender.start()
        except Exception:log.exception('作业状态模块初始化失败')

    def project(self,value):
        try:
            if 'report_facts' not in value.get('metadata',{}):return
            if self.journal and self.journal.record(value,self.enabled) and self.sender:self.sender.signal.set()
        except Exception:log.exception('作业状态未写入；本地任务继续执行')

    def save(self,value):
        super().save(value)
        self.project(value)

    def close(self):
        if self.sender:self.sender.stop()
