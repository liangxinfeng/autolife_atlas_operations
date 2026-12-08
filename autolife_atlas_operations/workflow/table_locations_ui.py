from PyQt5 import QtWidgets as Q


class LocationButton(Q.QPushButton):
    def __init__(self, owner, selected, map_name, single=False):
        super().__init__()
        self.owner=owner
        self.selected=list(selected)
        self.map_name=map_name
        self.single=single
        self.refresh()
        self.clicked.connect(self.choose)

    def isEditable(self):
        return False

    def refresh(self):
        text=' → '.join(self.selected) or ('原地丢弃' if self.single else '当前桌面')
        self.setText(text+' ▾')
        self.setToolTip(('丢垃圾航点：' if self.single else '按顺序清理：')+text)

    def choose(self):
        from .navigation_logic import waypoint_names, parking_chains
        data=self.owner.navigation.data
        names=waypoint_names(data)
        chains=data.get('parking_chains') or parking_chains(data.get('active_map'))
        dlg=Q.QDialog(self);dlg.setWindowTitle('丢垃圾航点' if self.single else '清理地点与顺序')
        layout=Q.QVBoxLayout(dlg);combo=Q.QComboBox();layout.addWidget(combo)
        if self.single:combo.addItem('原地丢弃','')
        for name in dict.fromkeys([*names,*chains]):
            if not self.single or name not in chains:
                combo.addItem(name+('（航点链）' if name in chains else ''),name)
        if self.single:
            if self.selected and combo.findData(self.selected[0])<0:combo.addItem(self.selected[0]+'（未找到）',self.selected[0])
            combo.setCurrentIndex(max(0,combo.findData(self.selected[0] if self.selected else '')))
        else:
            layout.addWidget(Q.QLabel('列表为空时清理当前桌面'))
            sites=Q.QListWidget();sites.addItems(self.selected);layout.addWidget(sites)
            bar=Q.QHBoxLayout();layout.addLayout(bar)
            def add():
                name=combo.currentData()
                if name and name not in [sites.item(i).text() for i in range(sites.count())]:sites.addItem(name)
            def move(delta):
                i=sites.currentRow();j=i+delta
                if 0<=i<sites.count() and 0<=j<sites.count():
                    sites.insertItem(j,sites.takeItem(i));sites.setCurrentRow(j)
            for label,fn in [('添加',add),('移除',lambda:sites.takeItem(sites.currentRow()) if sites.currentRow()>=0 else None),
                             ('上移',lambda:move(-1)),('下移',lambda:move(1))]:
                button=Q.QPushButton(label);button.clicked.connect(fn);bar.addWidget(button)
        buttons=Q.QDialogButtonBox(Q.QDialogButtonBox.Ok|Q.QDialogButtonBox.Cancel)
        buttons.accepted.connect(dlg.accept);buttons.rejected.connect(dlg.reject);layout.addWidget(buttons)
        if dlg.exec_()==dlg.Accepted:
            self.selected=([combo.currentData()] if combo.currentData() else []) if self.single else [sites.item(i).text() for i in range(sites.count())]
            self.map_name=data.get('active_map') if self.selected else None
            self.refresh()
