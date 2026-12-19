import sqlite3
import pytest


def sample(epoch):
    return dict(started=1,now=epoch+20,last=epoch,dial=14074000,slots=1,
                w=1,d=1,both=1,repeat=dict(n=0,w=0,d=0,both=0),status='Receiving',
                recent=[dict(epoch=epoch,w=1,d=1,both=1,hits=[dict(text='CQ TEST',hz=850,source='B')])],cqs=[])


def test_archive(tmp_path):
    from deepft8.dashboard import monitor_archive as a
    path=tmp_path/'log.sqlite3'
    db=a.connect(path)
    a.save(db,sample(30))
    db.close()
    db=a.connect(path)
    a.save(db,sample(30))
    data=sample(60)
    data['recent'].append(sample(45)['recent'][0])
    data['cqs']=[dict(text='CQ TEST',trail='BBB')]
    a.save(db,data)
    assert db.execute('select count(*) from slots').fetchone()==(3,)
    assert db.execute('select count(*) from snapshots').fetchone()==(2,)
    assert db.execute('select count(*) from cq_versions').fetchone()==(1,)
    assert db.execute('pragma integrity_check').fetchone()==('ok',)
    data['recent'][1]['hits'][0]['text']='conflict'
    with pytest.raises(ValueError):
        a.save(db,data)
    assert not path.stat().st_mode & 0o077


def test_bad_counts(tmp_path):
    from deepft8.dashboard import monitor_archive as a
    db=a.connect(tmp_path/'test.db')
    row=sample(30)
    row['recent'][0]['w']=2
    with pytest.raises(ValueError):
        a.save(db,row)
    assert db.execute('select count(*) from snapshots').fetchone()==(0,)
