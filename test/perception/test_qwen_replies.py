import io,json
from pathlib import Path
from unittest.mock import patch,Mock
import requests
import pytest
from PIL import Image
from autolife_atlas_operations import qwen_rules as rules
from autolife_atlas_operations.qwen_recognition import LocalQwen

@pytest.mark.parametrize('rule,value',[
 ('T',{'table':[0,1,900,999]}),('T',{'table':None}),
 ('L',{'remove':[{'item':'scrap','point_2d':[421,510]}]}),
 ('N',{'items':[]}),('Q',[]),('B',{'items':[]}),
 ('X',{'appearance':'foil','decision':'review'}),('W',{'外观':'折纸','处置':'待确认'}),('C',{'category':None})])
def test_valid_even_when_server_reports_length(rule,value):
 with patch.object(rules,'ask',return_value=(json.dumps(value),'length')) as ask:
  assert rules.structured('', '',b'',rule,[])==value
  assert ask.call_count==1

@pytest.mark.parametrize('rule,key',[('B','items'),('N','items'),('Q',None)])
def test_partial_list_discards_only_unfinished_tail(rule,key):
 row={'name':'paper','decision':'review','bbox_2d':[1,2,3,4],'point_2d':[2,3]}
 raw=('{"'+key+'":[' if key else '[')+json.dumps(row)+',{"name":"paper'
 notes=[]
 with patch.object(rules,'ask',return_value=(raw,'length')):
  value=rules.structured('', '',b'',rule,notes)
 assert (value[key] if key else value)==[row] and notes[0]['kept_rows']==1

@pytest.mark.parametrize('rule',['T','X','W','C','B','N','L','Q'])
def test_irrecoverable_does_not_raise(rule):
 notes=[]
 with patch.object(rules,'ask',return_value=('{"unfinished":','length')) as ask:
  result=rules.structured('', '',b'',rule,notes)
 assert notes and ask.call_count==2

def test_failed_crop_preserves_next_box():
 q=LocalQwen(Path('.'))
 with patch.object(rules,'ask',side_effect=[('bad','stop'),('bad','length'),('{"items":[{"name":"cup","bbox_2d":[25,20,30,50]}]}','stop')]):
  assert q.boxes(b'','first')==[]
  assert len(q.boxes(b'','second'))==1

def test_connection_loss_is_scoped_to_one_scan():
 notes=[]
 with patch.object(rules,'ask',side_effect=requests.ConnectionError('offline')) as ask:
  for key in ('T','L','Q'):assert rules.structured('', '',b'',key,notes) is None
 assert ask.call_count==1 and notes[0]['finish']=='service_unavailable'

def test_repeated_incomplete_scraps_do_not_become_clear_without_confirmation(tmp_path):
 source=tmp_path/'rules.json';source.write_text(json.dumps({key:key for key in rules.SCHEMA}))
 buf=io.BytesIO();Image.new('RGB',(96,54)).save(buf,'JPEG')
 def reply(endpoint,prompt,content,limit,schema):
  if schema==rules.SCHEMA['T']:return '{"table":[0,0,1000,1000]}','stop'
  if schema==rules.SCHEMA['L']:return '{"remove":[{"item":"scrap","point_2d":[220,330]},{"item":"','length'
  if schema==rules.SCHEMA['N']:return '{"items":[{"name":"cup","point_2d":[770,550],"decision":"clear"}]}','stop'
  return '[]','stop'
 with patch.object(rules,'ask',side_effect=reply):
  found=rules.review_image(buf.getvalue(),'',source)
 assert [(x['name'],x['decision']) for x in found['items']]==[('scrap','REVIEW'),('cup','CLEAR')]


def test_protect_whole_tissue_supply_but_keep_detached_scrap_eligible():
    import numpy as np
    q=Mock()
    q.notes=[]
    q.boxes.return_value=[('supply',np.array([.1,.1,.5,.7]))]
    def item(x):
        m=np.zeros((100,100),bool);m[20:40,x:x+12]=True
        return dict(cleanup=dict(decision='CLEAR'),mask=m)
    items=[item(25),item(49),item(76)]
    LocalQwen.review_protected_items(q,b'',items,100,100,'intact personal belongings')
    assert [v['cleanup']['decision'] for v in items]==['KEEP','CLEAR','CLEAR']


def test_review_uses_same_whole_instance_for_point_inside_print():
    import numpy as np
    from autolife_atlas_operations.point_selection import choose_mask
    masks=np.zeros((3,100,130),bool)
    masks[0,40:52,52:64]=True
    masks[1,20:80,26:94]=True
    masks[2]=True
    m,_=choose_mask(masks,[.99,.90,.95],(56,44),reference_box=[25,19,95,81])
    np.testing.assert_array_equal(m,masks[1])


def test_crop_edge_recovers_complete_instance_without_switching_to_neighbour():
    import numpy as np
    q=LocalQwen(Path('.'))
    rgb=np.zeros((400,600,3),np.uint8)
    partial=[('bag',np.array([0,.1,.7,.9]))]
    full=[('other',np.array([.68,.2,.86,.8])),('bag',np.array([.12,.19,.53,.84]))]
    with patch.object(q,'boxes',side_effect=[partial,full]) as locate:
        b,_=q.object_at_point(rgb,b'full',np.array([260,210]),'bag')
    np.testing.assert_allclose(b,[72.,76.,318.,336.])
    assert locate.call_count==2


def test_missing_full_frame_box_preserves_crop_candidate():
    import numpy as np
    q=LocalQwen(Path('.'));rgb=np.zeros((400,600,3),np.uint8)
    with patch.object(q,'boxes',side_effect=[[('bag',np.array([0,.1,.7,.9]))],[]]):
        b,_=q.object_at_point(rgb,b'full',np.array([260,210]),'bag')
    assert b is not None


def test_protected_object_and_review_never_enter_cleanup_queue_without_reason():
    from autolife_atlas_operations.table_cleanup import candidates
    items=[dict(id=i,cleanup=dict(on_table=True,decision=d,reason='')) for i,d in enumerate(('KEEP','REVIEW','CLEAR'))]
    assert candidates(items)==[2]
