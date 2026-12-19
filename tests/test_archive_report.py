import sqlite3
import pytest
from deepft8.dashboard import monitor_archive as archive
from deepft8.dashboard import archive_report as report
from tests.test_monitor_archive import sample


def test_two_runs(tmp_path):
    path=tmp_path/'log.db'
    db=archive.connect(path)
    for epoch in [30,45,90]:
        row=sample(epoch)
        row.update(wins=0,losses=0,ties=1,wOnly=0,dOnly=0,dropped=0,errors=0,lag=5)
        if epoch==45:
            row.update(slots=2,w=2,d=2,both=2,ties=2)
        if epoch==90:
            row['started']=65
        archive.save(db,row)
    db.close()
    result=report.inspect(path)
    assert result['combined']['slots']==3
    assert result['combined']['w']==3
    assert result['gaps']==[dict(after=45,before=90,missing=2)]
    assert result['detailed']==3


def test_missing(tmp_path):
    with pytest.raises(sqlite3.OperationalError):
        report.inspect(tmp_path/'missing')
    assert not (tmp_path/'missing').exists()


def test_repeat_confirmation():
    def hit(t,source,hz=900,dial=14074000):
        return (1,t,dial,[dict(source=source,text='CQ K1ABC EM00',hz=hz)])
    rows=[hit(0,'W'),hit(15,'B'),hit(30,'B',906),hit(60,'B',900,7074000),
          hit(90,'B'),hit(120,'D'),hit(150,'B'),hit(300,'W')]
    assert report.confirmation(rows)=={'W':{'total':2,'shared_nearby':1,'bracketed':0},
                                       'D':{'total':1,'shared_nearby':1,'bracketed':1}}


def test_rolling_refused():
    with pytest.raises(ValueError):
        report.combine([dict(started=1,observed=90000,last=89970)])
