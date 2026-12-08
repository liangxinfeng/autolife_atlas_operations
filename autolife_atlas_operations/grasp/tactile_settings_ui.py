"""夹紧参考设置。示教仅订阅已运行的原厂触觉服务。"""
from autolife_atlas_operations.bundle_layout import location
import json
import sys
from PyQt5 import QtCore as C,QtWidgets as Q
from .core import atomic_json
from .tactile_grip import METRIC,MODEL,checked_settings


class TactileSettings(Q.QWidget):
    def __init__(self,owner):
        super().__init__(owner);self.owner=owner
        self.path=location(owner.root, 'data/tactile_grip.json');self.reader=None
        self.settings={'model_id':MODEL,'metric':METRIC,'enabled':False}
        if self.path.exists():self.settings.update(json.loads(self.path.read_text()))
        layout=Q.QVBoxLayout(self);layout.setContentsMargins(0,0,0,0)
        self.active=Q.QCheckBox('以夹爪力度为抓取参考');layout.addWidget(self.active)
        row=Q.QHBoxLayout();layout.addLayout(row)
        row.addWidget(Q.QLabel('夹紧阈值'))
        self.value=Q.QLineEdit();row.addWidget(self.value)
        self.teach=Q.QPushButton('取左爪当前力度');row.addWidget(self.teach)
        self.hint=Q.QLabel();self.hint.setWordWrap(True);layout.addWidget(self.hint)
        self.active.setChecked(bool(self.settings.get('enabled')))
        self.show_value()
        self.active.toggled.connect(self.save);self.value.editingFinished.connect(self.save)
        self.teach.clicked.connect(self.capture)

    def show_value(self):
        target=self.settings.get('target')
        self.value.setText(str(target) if target is not None else '')
        limits=self.settings.get('rated_range')
        self.hint.setText(('额定范围 %s–%s %s'%(*limits,self.settings.get('unit',''))) if limits
                          else '可输入正数，回车保存，也可取左爪当前力度。单位为传感器原始读数，厂家量程待确认。')
        self.value.setToolTip('取每指最大的法向测点读数，再取两指中的较小值。')

    def selected(self):
        if not self.active.isChecked():return None
        checked_settings(self.settings)
        return dict(self.settings)

    def save(self,*_):
        try:
            model=dict(self.settings,enabled=self.active.isChecked())
            text=self.value.text().strip()
            if text:model['target']=float(text)
            elif model.get('target') is not None:raise ValueError('请输入大于零的夹紧阈值')
            if model.get('enabled') or 'target' in model:checked_settings(model)
            if model == self.settings:return
            atomic_json(self.path,model);self.settings=model
            self.owner.invalidate_plan();self.owner.status.setText('夹紧参考已保存，下次规划使用新设置')
        except (ValueError,KeyError,OSError) as exc:
            self.active.blockSignals(True);self.active.setChecked(bool(self.settings.get('enabled')));self.active.blockSignals(False)
            self.show_value();self.owner.status.setText('夹紧参考未保存：'+str(exc))

    def capture(self):
        if self.reader is not None:return
        proc=C.QProcess(self);self.reader=proc;self.teach.setEnabled(False)
        def finish(*_):
            if self.reader is not proc:return
            self.reader=None;self.teach.setEnabled(True)
            try:
                if proc.exitCode()!=0:raise ValueError('请检查左爪是否正在夹持，以及触觉数据是否正常')
                value=float(json.loads(bytes(proc.readAllStandardOutput()).decode())['target'])
                model=dict(self.settings,taught_target=value,target=value)
                checked_settings(model);atomic_json(self.path,model);self.settings=model;self.show_value()
                self.owner.invalidate_plan();self.owner.status.setText('已保存左爪当前夹紧参考')
            except (ValueError,KeyError,OSError) as exc:self.owner.status.setText('示教失败：'+str(exc))
            proc.deleteLater()
        proc.finished.connect(finish);proc.errorOccurred.connect(lambda err:finish() if err==C.QProcess.FailedToStart else None)
        proc.start(sys.executable,['-m','autolife_atlas_operations.tactile_grip'])

