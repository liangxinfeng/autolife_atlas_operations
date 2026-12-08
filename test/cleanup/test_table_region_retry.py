import numpy as np
from autolife_atlas_operations.table_cleanup import missed_table_regions,report

def test_search_table_coordinates_and_exclude_the_table():
    f={'image':np.zeros((30,40,3),np.uint8)}
    tables=[{'box':[8,10,28,25]}];seen=[]
    def detect(frame,mode,prompt):
        assert frame['image'].shape[:2]==(15,20)
        m=np.zeros((15,20),bool);m[3:8,4:11]=True
        seen.append(1)
        return [dict(mask=m,box=[4,3,11,8]),dict(mask=np.ones_like(m),box=[0,0,20,15])]
    result=missed_table_regions(detect,f,tables,[{'box':[0,0,12,11],'mask':np.zeros((30,40),bool)}])
    assert len(result)==1 and result[0]['box']==[12,13,19,18]
    expected=np.zeros((30,40),bool);expected[13:18,12:19]=True
    assert np.array_equal(result[0]['mask'],expected)
    assert not missed_table_regions(detect,f,tables,result) and len(seen)==1

def test_report_identifies_excluded_candidate():
    items=[dict(id=3,cleanup=dict(on_table=False,kind='废纸团',reason='无重叠',image_region='上方')),
           dict(id=4,cleanup=dict(on_table=True,kind='纸巾团',reason=''))]
    result=report(items,{},4)
    assert result['picked']==4 and result['remaining']==0
    assert '桌面框外已跳过：#3 废纸团（画面上方）' in result['text']

