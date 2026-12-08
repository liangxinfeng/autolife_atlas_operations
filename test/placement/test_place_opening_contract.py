"""Placement releases the calibrated jaw regardless of current or legacy visual estimates."""
import json
import pytest
from test.placement.test_place_release import scenario
from test.placement.test_vendor_place import fixture
from autolife_atlas_operations.vendor_place_planning import record_release_opening


def prepared(tmp_path,side):
    plan=fixture(side)
    curve=tmp_path/'calibration.json'
    curve.write_text(json.dumps(dict(robot_id=345,hardware='dm_type1',measured=True,
        arms={a:[[5,330],[45,180],[90,10]] for a in ('left','right')})))
    plan['config']['gripper_width_calibration']=str(curve)
    return plan


@pytest.mark.parametrize('side',['left','right'])
@pytest.mark.parametrize('estimate',[.001,.055,.088,.14,.24,None])
def test_place_width_does_not_change_calibrated_open_and_withdraw(tmp_path,side,estimate):
    plan=prepared(tmp_path,side)
    grasp={} if estimate is None else {'grasp_width_m':estimate,'minimum_opening_m':estimate+.004}
    record_release_opening(plan,grasp,plan['config'])
    assert plan['release_opening_m']==.09
    assert plan.get('grasp_width_m')==estimate
    assert 'release_minimum_opening_m' not in plan
    elapsed,_=scenario(tmp_path,side,plan_override=plan)
    assert elapsed<5.


def test_release_diagnostic_matches_calibrated_command_not_maximum_stroke(tmp_path):
    plan=prepared(tmp_path,'left');cfg=dict(plan['config'],gripper_open_deg=180.)
    record_release_opening(plan,{'grasp_width_m':.14},cfg)
    assert plan['release_opening_m']==.045


@pytest.mark.parametrize('previous',[{},dict(release_opening_m=.065,release_minimum_opening_m=.055),
    dict(release_opening_m=.090,release_minimum_opening_m=.14)])
def test_old_plan_full_open_command_uses_current_calibration(tmp_path,previous):
    plan=prepared(tmp_path,'right');plan.pop('release_opening_m',None)
    plan.update(previous,grasp_width_m=.14)
    elapsed,_=scenario(tmp_path,'right',plan_override=plan)
    assert elapsed<5.


@pytest.mark.parametrize('fault',['用户停止','通信离线'])
def test_release_cancellation_still_prevents_return(tmp_path,fault):
    with pytest.raises(ValueError,match=fault):
        scenario(tmp_path,fault=fault,plan_override=prepared(tmp_path,'right'))
