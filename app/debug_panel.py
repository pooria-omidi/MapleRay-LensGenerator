"""Optional acceptance filters. The normal generator never relaxes its own checks."""
from PySide6.QtCore import Signal, Qt
from PySide6.QtWidgets import QAbstractSpinBox,QCheckBox,QDialog,QDoubleSpinBox,QGridLayout,QWidget
from style import box,button,label,rule,MUTED,BLUE,fitted_content
from review import measurements, failed

FIELDS = {
    'distortion':('Max distortion',2.,0.,100.,'%','d-line chief-ray image height versus rectilinear or paraxial mapping. Skipped on axis.'),
    'chief':('Max chief-ray angle',25.,0.,90.,'°','Maximum d-line chief-ray angle from the sensor normal across 41 fields.'),
    'track':('Max total track',100.,.1,20000.,'mm','From the first surface vertex to the sensor. Excludes object distance.'),
    'image_gap':('Min image gap',5.,0.,20000.,'mm','Last surface vertex to the actual image plane.'),
    'center':('Min center thickness',1.8,.1,10.,'mm','Minimum axial glass thickness.'),
    'edge':('Min edge thickness',1.,.05,10.,'mm','Glass thickness at the shared clear radius.'),
    'ratio':('Max thickness ratio',2.5,1.,20.,'×','Larger of edge / center and center / edge for each element.'),
    'diameter':('Max diameter / center thickness',10.,1.,100.,'×','Largest clear diameter divided by center thickness, per element.'),
    'air':('Min air gap',.5,.01,10.,'mm','Surface spacing across an air gap, including gaps with a stop. Skipped for a single group.'),
    'clearance':('Min stop clearance',.25,.01,10.,'mm','Closest axial or rim spacing between the stop and a surface.'),
    'slope':('Max |curvature| × radius',.85,.05,.99,'','Dimensionless steepness at the surface rim.'),
    'rms':('Max RMS radius',5.,.01,25.,'µm','Optical acceptance limit. Lower values can reduce yield.')
}

class Limits(QWidget):
    changed=Signal()
    def __init__(self,selected):
        super().__init__()
        self.metrics={}
        self.rows={}
        grid=QGridLayout(self)
        grid.setContentsMargins(0,0,0,0)
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(10)
        grid.setColumnStretch(0,1)
        for j,title in enumerate(['CONSTRAINT','THRESHOLD','ACTUAL']):
            grid.addWidget(label(title,11,600,MUTED),0,j)
        for i,(key,(name,default,lo,hi,unit,tip)) in enumerate(FIELDS.items(),1):
            check=QCheckBox(name)
            check.setToolTip(tip)
            spin=QDoubleSpinBox()
            spin.setDecimals(3)
            spin.setRange(lo,hi)
            spin.setButtonSymbols(QAbstractSpinBox.NoButtons)
            spin.setSingleStep(.01 if key=='slope' else .1)
            spin.setSuffix(' '+unit if unit else '')
            spin.setFixedSize(112,32)
            spin.setStyleSheet('QDoubleSpinBox{border:1px solid #ccd8e9;border-radius:5px;padding:3px;background:white;} QDoubleSpinBox:disabled{color:#93a2b8;background:#f5f7fa;}')
            actual=label('—',13,600,MUTED)
            actual.setMinimumWidth(70)
            for j,item in enumerate([check,spin,actual]): grid.addWidget(item,i,j)
            self.rows[key]=check,spin,actual
            check.toggled.connect(spin.setEnabled)
            check.toggled.connect(self.refresh)
            spin.valueChanged.connect(self.refresh)
        self.restore(selected)

    def restore(self,limits):
        for k,(c,s,_) in self.rows.items():
            s.setValue(limits.get(k,FIELDS[k][1]))
            c.setChecked(k in limits)
            s.setEnabled(c.isChecked())
        self.refresh()

    def options(self):
        return {k:s.value() for k,(c,s,_) in self.rows.items() if c.isChecked()}

    def refresh(self,*args):
        bad=failed(self.metrics,self.options()) if self.metrics else []
        for k,(c,s,a) in self.rows.items():
            a.setText(f'{self.metrics[k]:.3f}' if self.metrics.get(k) is not None else '—')
            color=MUTED if self.metrics.get(k) is None or not c.isChecked() else '#bd402b' if k in bad else '#087660'
            a.setStyleSheet(f'color:{color};background:transparent')
        self.changed.emit()

class DebugPanel(QDialog):
    def __init__(self,studio):
        super().__init__(studio)
        self.setWindowTitle('Generation constraints')
        content=fitted_content(self,(540,776),(580,796))
        self.setStyleSheet('QDialog{background:white;} QCheckBox{spacing:8px;}')
        layout=box(content,margin=20,gap=10)
        layout.addWidget(label('Generation constraints',20,700))
        note=label('Apply thresholds to the current batch and future runs. Duplicate filtering only affects future searches.',13,400,MUTED)
        note.setWordWrap(True)
        layout.addWidget(note)
        layout.addWidget(rule())
        self.limits=Limits(studio.debug_limits)
        current=studio.current()
        if current: self.limits.metrics=current.metrics
        layout.addWidget(self.limits)
        layout.addWidget(rule())
        self.unique=QCheckBox('Skip similar layouts in a batch')
        self.unique.setChecked(studio.unique)
        self.unique.setToolTip('Same topology and stop slot, Δ(c·f) ≤ 0.05 and Δ(z/f) ≤ 0.004, including stop position.')
        layout.addWidget(self.unique)
        self.status=label('',13,600,BLUE)
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.unique.toggled.connect(self.update_state)
        self.limits.changed.connect(self.update_state)
        self.limits.refresh()
        line=box(across=True,gap=8)
        reset=button('Clear all','reset')
        reset.clicked.connect(lambda:self.limits.restore({}))
        reset.clicked.connect(lambda:self.unique.setChecked(False))
        preset=button('Starter limits',role='outline')
        preset.clicked.connect(lambda:self.limits.restore({k:v[1] for k,v in FIELDS.items()
                                if k in ('center','edge','ratio','diameter','air','clearance','slope')}))
        line.addWidget(preset)
        line.addWidget(reset)
        line.addStretch()
        cancel=button('Cancel',role='outline')
        cancel.clicked.connect(self.reject)
        line.addWidget(cancel)
        self.apply=button('Apply',role='primary',height=36)
        self.apply.clicked.connect(self.accept)
        line.addWidget(self.apply)
        layout.addLayout(line)

    def update_state(self):
        opts=self.limits.options()
        msg=f'{len(opts)+int(self.unique.isChecked())} enabled'
        if self.limits.metrics:
            bad=failed(self.limits.metrics,opts)
            msg+='   ·   '+(f'{len(bad)} failed on selected lens' if bad else 'Selected lens passes')
        self.status.setText(msg)
