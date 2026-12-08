"""Read the live ROS graph before applying a known S3 driver adaptation."""
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time


ARM_OLD = '4d990770d872b4a3c990b0ab6aeecf05e8dcce239215a7aef7131ae8010ee35d'
ARM_FIXED = '3bedd3198bad8472ee06346fbdd517fa2aa9bb8136935b00456d2461b3ec9e7d'
STOCK_MAIN = 'b845ebecbadae70a27563f23772c33624b40a52b0c37e04af9119c40b6945398'
SPLIT_MAIN = '76d0339718cc1e8e5f6e1b5b044e9aacee79ba2baa5b948f6152cc249fd4e2d0'
ATLAS_MAIN = '5388f6dba302da0f50bbc0eac9b8f722b60aa0dfcb399fe95111d82f151ad982'
STOCK_SUPPORT = {'process_worker.py': '6f27f81f3ba44f244c9a31dd3f2aae096de0beaf8bc8d61edcaa692123af2cb8',
                 'utils.py': 'bd0b4810de62f9d0664f779c706fa0d6c93bbc79936d6e7c3e386ef08f2c0924'}
VENDOR = Path(__file__).resolve().parent / 'vendor'
TF_OLD = 'feccb059531126f85581a3083f5f7153e8f3ec6ee4e1e784ee1b22b6c95b1a51'
TF_FIXED = '89701d8e6c08580789cc678140e694ffd142d6c438a20e73856eb9dea626419c'
CUSTOM = 'e28c027c00369fede06533d889e0ad387bb878216e2a83a339cb2debdfd8c0c4'
STANDARD = '41a30478853d01c2f6c58a924b113e78afec4c480a912e05bd96c150440c37a5'
EXISTING = '102138957e330df75370f213adde58e75836f59203e6eeba5dd9ea903e35d1a3'
SERVICE_NAMES = ('hold_session', 'loaded_session', 'grasp_finish')


def digest(data):
    return hashlib.sha256(data).hexdigest()


def replacement(path, convert):
    path = path.resolve(strict=True)
    before = path.read_bytes()
    after = convert(before)
    compile(after, str(path), 'exec')
    return path, before, after


def install_changes(changes, backup_root):
    for path, before, after in changes:
        if before == after:
            continue
        if before is None:
            # Publish the complete module before its import hook; never overwrite another provider.
            with tempfile.NamedTemporaryFile(dir=path.parent) as tmp:
                tmp.write(after)
                tmp.flush()
                os.chmod(tmp.name, 0o644)
                os.link(tmp.name, path)
            print(f'已安装 {path}', flush=True)
            continue
        if path.read_bytes() != before:
            raise ValueError(f'准备期间文件已变化：{path}')
        backup = backup_root / digest(str(path).encode())[:16] / (digest(before) + '.py')
        backup.parent.mkdir(parents=True, exist_ok=True)
        if not backup.exists():
            with tempfile.NamedTemporaryFile(dir=backup.parent) as tmp:
                tmp.write(before)
                tmp.flush()
                os.link(tmp.name, backup)
        if backup.read_bytes() != before:
            raise ValueError(f'原件备份校验失败：{backup}')
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            temp = Path(tmp.name)
        try:
            temp.write_bytes(after)
            shutil.copymode(path, temp)
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)
        print(f'已适配 {path}，原件 {backup}', flush=True)


def patched(data, filename, patchname, expected):
    with tempfile.TemporaryDirectory() as folder:
        target = Path(folder) / filename
        target.write_bytes(data)
        subprocess.run(['patch', '--batch', '--forward', '--fuzz=0', '-p1', '-i', str(VENDOR/patchname)],
                       cwd=folder, check=True, stdout=subprocess.DEVNULL)
        result = target.read_bytes()
    if digest(result) != expected:
        raise ValueError('保持补丁结果与已验证驱动不一致')
    return result


def arm_adapter(data):
    if digest(data) == ARM_FIXED:
        return data
    if digest(data) != ARM_OLD:
        raise ValueError('当前机械臂驱动版本未验证，保留原件')
    return patched(data, 'hold_session_adapter.py', 'loaded-hold.patch', ARM_FIXED)


def running_arm(unit, argv):
    """Resolve the import path using the service environment, without importing the driver."""
    overlay = len(argv) > 1 and Path(argv[-1]).name == 'run_arm.py'
    if not overlay and not any(argv[i:i+2] == ['-m', 'autolife_robot_arm.main'] for i in range(1,len(argv))):
        raise ValueError('不支持的原厂服务启动方式')
    pid = subprocess.check_output(['systemctl','--user','show',unit,'-p','MainPID','--value'],text=True)
    proc = Path('/proc') / str(int(pid))
    if (proc/'cmdline').read_bytes().decode().rstrip('\0').split('\0') != argv:
        raise ValueError('原厂服务已切换，请重新部署')
    env = dict(v.split(b'=',1) for v in (proc/'environ').read_bytes().split(b'\0') if b'=' in v)
    query = ("from importlib.machinery import PathFinder as F; "
             "p=F.find_spec('autolife_robot_arm'); "
             "print(F.find_spec('autolife_robot_arm.main',p.submodule_search_locations).origin)")
    entry = Path(subprocess.check_output([argv[0],'-c',query],cwd=proc/'cwd',env=env,
                                         text=True,timeout=8).strip()).resolve(strict=True)
    if entry.name != 'main.py' or entry.parent.name != 'autolife_robot_arm':
        raise ValueError('无法确认实际驱动目录')
    return entry, Path(argv[-1]).resolve(strict=True) if overlay else None


def arm_changes(entry, overlay, services):
    original = entry.read_bytes()
    version = digest(original)
    for name, signature in STOCK_SUPPORT.items():
        if digest((entry.parent/name).read_bytes()) != signature:
            raise ValueError(f'原厂驱动 {name} 版本未验证，保留原件')
    bridge = VENDOR/'current/autolife343_ext/migration_sync_bridge.py'
    if overlay:
        # A 343-style loader intercepts imports: modifying the underlying main would be ineffective.
        for name in ('run_arm.py','main.py','process_worker.py'):
            if (overlay.parent/name).read_bytes() != (VENDOR/'current'/name).read_bytes():
                raise ValueError(f'在用扩展 {name} 版本未验证，保留原件')
        target = overlay.parent/'autolife343_ext/migration_sync_bridge.py'
        if version != STOCK_MAIN or digest(target.read_bytes()) not in (
                '2eed08bfd0cdecf9313a1f9e5fddaafd9a097c2fc1f7d85fc38ac8262c73ff5e', digest(bridge.read_bytes())):
            raise ValueError('在用扩展与原厂版本不匹配')
        return []  # This version already registers all three; reload and verify.
    if version == SPLIT_MAIN:
        return [replacement(entry.with_name('hold_session_adapter.py'), arm_adapter)]
    if version not in (STOCK_MAIN, ATLAS_MAIN):
        raise ValueError(f'未验证的原厂入口 {entry} ({version[:12]})，保留原件')
    if version == STOCK_MAIN and services:
        raise ValueError('出厂入口没有保持服务，但发现已有提供者；请核对归属')
    target = entry.with_name('atlas_hold_bridge.py')
    source = bridge.read_bytes()
    compile(source, str(target), 'exec')
    if target.is_symlink():
        raise ValueError(f'已有不同来源的桥接：{target}')
    existing = target.read_bytes() if target.exists() else None
    if existing is not None and existing != source:
        raise ValueError(f'已有不同版本的桥接：{target}')
    changes = [(target, existing, source)]
    if version == STOCK_MAIN:
        result = patched(original, 'main.py', 'register-hold.patch', ATLAS_MAIN)
        compile(result, str(entry), 'exec')
        changes.append((entry, original, result))
    return changes


def tf_adapter(data):
    if digest(data) == TF_FIXED:
        return data
    if digest(data) != TF_OLD:
        raise ValueError('里程计转换模块版本未验证，保留原件')
    result = data.replace(b'def __init__(self, node):',
                          b"def __init__(self, node, odom_topic='/topic_gv_wheel_odom_0_348'):")
    result = result.replace(b"Odometry, '/topic_gv_wheel_odom_0_348', self.on_odometry",
                            b'Odometry, odom_topic, self.on_odometry')
    if digest(result) != TF_FIXED:
        raise ValueError('里程计适配结果校验失败')
    return result


def lidar_launcher(data, robot, domain, topic):
    text = data.decode()
    marker = '    odometry_tf = OdometryTfBridge(node, ' + repr(topic) + ')'
    if marker in text:
        # Reconstruct and validate the supported stock entry on a retry.
        original = text.replace(marker, '    odometry_tf = OdometryTfBridge(node)')
        if 'from autolife_s3_support.odometry_tf import OdometryTfBridge' in original:
            original = original.replace('from autolife_s3_support.odometry_tf import OdometryTfBridge\n', '')
            original = original.replace('    odometry_tf = OdometryTfBridge(node)\n', '')
        if lidar_launcher(original.encode(), robot, domain, topic) != data:
            raise ValueError('已有的激光入口与已验证版本不同')
        return data
    neutral = re.sub('_' + domain + '_' + robot + r'\b', '_{domain}_{robot}', text).replace(robot, '{robot}')
    version = digest(neutral.encode())
    if version == EXISTING:
        return data
    if version == STANDARD:
        return text.replace('    odometry_tf = OdometryTfBridge(node)', marker).encode()
    if version == CUSTOM:
        text = text.replace('from autolife_s3_support.geometry import',
                            'from autolife_s3_support.odometry_tf import OdometryTfBridge\nfrom autolife_s3_support.geometry import')
        return text.replace('    broadcaster.sendTransform(transforms)\n',
                            '    broadcaster.sendTransform(transforms)\n' + marker + '\n').encode()
    raise ValueError('当前激光服务的入口与已验证的 S3 版本不同，保留原件')


def wheel_topic(robot, domain):
    profile = os.environ.get('ROBOT_PLATFORM_PROFILE')
    if profile:
        from robot_platform_profile import load_profile
        p = load_profile(profile)
        if (str(p.robot_id), str(p.domain_id)) != (robot, domain):
            raise ValueError('导航配置与本机原厂编号或 ROS 域不一致')
        return p.interface('odom_topic')
    return f'/topic_gv_wheel_odom_{domain}_{robot}'


def probe(topic, suffix, seconds=5):
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from rclpy.time import Time
    from nav_msgs.msg import Odometry
    from std_msgs.msg import String
    from std_srvs.srv import SetBool
    from rclpy.impl.implementation_singleton import rclpy_implementation
    from tf2_ros import Buffer, TransformListener, TransformException
    n = Node('atlas_deploy_probe_' + str(os.getpid()))
    buffer = Buffer()
    listener = TransformListener(buffer, n)
    clients = {name: n.create_client(SetBool, f'/control_independent_sync_{name}_{suffix}')
               for name in SERVICE_NAMES}
    stamps = {'wheel': set(), 'tf': set()}
    result = {'state': None, 'state_time': 0., 'services': set()}
    def record(key, stamp, pose, rotation):
        ts = stamp.sec + stamp.nanosec * 1e-9
        if (-.1 <= n.get_clock().now().nanoseconds * 1e-9 - ts <= .75
                and all(math.isfinite(v) for v in (pose.x, pose.y, pose.z))
                and abs(sum(v*v for v in (rotation.x, rotation.y, rotation.z, rotation.w)) - 1) < .02):
            stamps[key].add(ts)
    def wheel(m):
        if m.header.frame_id == 'odom' and m.child_frame_id == 'base_link':
            record('wheel', m.header.stamp, m.pose.pose.position, m.pose.pose.orientation)
    def state(m):
        try:
            value = json.loads(m.data)['state']
        except (ValueError, TypeError, KeyError):
            return
        if type(value) is int:
            result.update(state=value, state_time=time.monotonic())
    n.create_subscription(Odometry, topic, wheel, qos_profile_sensor_data)
    n.create_subscription(String, '/robot_state_topic_' + suffix, state, 10)
    try:
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            rclpy.spin_once(n, timeout_sec=.08)
            try:
                tf = buffer.lookup_transform('odom', 'base_link', Time())
                record('tf', tf.header.stamp, tf.transform.translation, tf.transform.rotation)
            except TransformException:
                pass
            result['services'] = {name for name,client in clients.items() if client.service_is_ready()}
            if len(result['services']) == 3 and len(stamps['tf']) >= 3 and len(stamps['wheel']) >= 3 and result['state'] is not None:
                break
        now = n.get_clock().now().nanoseconds * 1e-9
        result.update({k: len(s) >= 3 and now-max(s) < .75 for k,s in stamps.items()})
        if time.monotonic() - result['state_time'] > 1:
            result['state'] = None
        owners = {key: [] for key in SERVICE_NAMES}
        for name, space in n.get_node_names_and_namespaces():
            try:
                offered = dict(n.get_service_names_and_types_by_node(name, space))
            except rclpy_implementation.NodeNameNonExistentError:
                continue
            for key, client in clients.items():
                if client.srv_name in offered:
                    owners[key].append(space.rstrip('/')+'/'+name)
        result['owners'] = owners
        return result
    finally:
        listener.unregister()
        n.destroy_node()


def unit_process(names):
    for name in names:
        pid = subprocess.check_output(['systemctl','--user','show',name,'-p','MainPID','--value'], text=True).strip()
        if pid.isdigit() and int(pid) > 0:
            argv = Path('/proc', pid, 'cmdline').read_bytes().decode().rstrip('\0').split('\0')
            return name, argv
    raise ValueError('未找到运行中的服务：' + ' / '.join(names))


def lidar_changes(ws, robot, domain, topic):
    import autolife_s3_support.odometry_tf as module
    unit, argv = unit_process(['autolife-s3-front-scan.service'])
    files = [Path(a) for a in argv[1:] if a.startswith('/') and Path(a).is_file()]
    if len(files) != 1:
        raise ValueError('无法唯一确认前激光服务的活动入口')
    library = Path(module.__file__).resolve()
    entry = files[0].resolve()
    if entry.name == 's3_lidar_bridge':
        entry = library.with_name('lidar.py')
    paths = {library: tf_adapter, entry: lambda data: lidar_launcher(data, robot, domain, topic)}
    # On a copied colcon install, keep the source and the installed module in sync.
    for target, convert in list(paths.items()):
        if target.parent == library.parent:
            copies = list((ws/'src').glob('**/autolife_s3_support/' + target.name))
            if len(copies) > 1:
                raise ValueError('存在多个 S3 支持包源码，请确认当前构建来源')
            for copy in copies:
                paths[copy.resolve()] = convert
    return unit, [replacement(path, convert) for path,convert in paths.items()]


def check_arm_owners(live, suffix):
    owners = live.get('owners', {})
    expected = '/node_arm_vr_control_service_' + suffix
    for key, nodes in owners.items():
        if nodes and (nodes != [expected] or key not in live['services']):
            raise ValueError(f'保持接口 {key} 的服务类型或提供者冲突：{nodes}')
        if key in live['services'] and not nodes:
            raise ValueError(f'发现 {key}，尚未确认其提供者')


def capability_ready(part, live):
    if part == '机械臂保持':
        owners = live.get('owners')
        return (set(SERVICE_NAMES) == live['services'] and live['state'] is not None
                and (owners is None or (all(len(owners[k])==1 for k in SERVICE_NAMES)
                     and len({owners[k][0] for k in SERVICE_NAMES})==1)))
    return live['tf']


def main():
    import rclpy
    robot, domain = os.environ['ROBOT_ID'], os.environ['ROS_DOMAIN_ID']
    if not robot.isdecimal() or not domain.isdecimal():
        raise ValueError('本机编号或 ROS 域无效')
    topic = wheel_topic(robot, domain)
    suffix = f'{domain}_{robot}'
    backup = Path(os.environ.get('XDG_STATE_HOME', Path.home()/'.local/state'))/'autolife-atlas/vendor-rollback'
    rclpy.init()
    try:
        live = probe(topic, suffix)
        errors = []
        for part in ('机械臂保持', '里程计坐标链'):
            arm = part == '机械臂保持'
            if capability_ready(part,live):
                print(part + '已就绪，复用本机接口')
                continue
            try:
                if arm:
                    if live['state'] is None or live['state'] != 0:
                        raise ValueError('原厂状态离线或控制会话正在使用')
                    check_arm_owners(live, suffix)
                    unit, argv = unit_process(['arm-control-service.service','autolife-v3-arm.service'])
                    entry, overlay = running_arm(unit, argv)
                    changes = arm_changes(entry, overlay, live['services'])
                    print('机械臂缺少：'+', '.join(sorted(set(SERVICE_NAMES)-live['services']))
                          +'；在用入口：'+str(overlay or entry), flush=True)
                else:
                    if not live['wheel']:
                        raise ValueError('未收到有效且持续更新的本机轮式里程计：' + topic)
                    unit, changes = lidar_changes(Path(os.environ['ATLAS_WORKSPACE']), robot, domain, topic)
                install_changes(changes, backup)
                notice = ('请确认双臂与身体有支撑、空爪、无人操作；重启可能释放保持力并校准夹爪'
                          if arm else '请确认导航空闲、底盘停稳；重启会短暂中断激光')
                if not sys.stdin.isatty() or input(f'{notice}。现在重启 {unit}？[y/N] ').strip().lower() != 'y':
                    raise ValueError('适配文件已准备，待现场确认后重新执行 ./deploy')
                live = probe(topic, suffix)
                if not capability_ready(part,live):
                    if arm and live['state'] != 0:
                        raise ValueError('机械臂状态已变化，已取消重启')
                    if arm:
                        check_arm_owners(live,suffix)
                    subprocess.run(['systemctl','--user','restart',unit], check=True, timeout=90)
                    for _ in range(4):
                        live = probe(topic, suffix)
                        if capability_ready(part,live):
                            break
                    if not capability_ready(part,live):
                        raise ValueError('重启后仍未通过实时验证，请检查服务日志和上方备份')
                print(part + '已通过实时验证')
            except (OSError, ValueError, ImportError, RuntimeError, subprocess.SubprocessError) as exc:
                errors.append(f'{part}：{exc}')
        if errors:
            raise ValueError('；'.join(errors))
    finally:
        rclpy.shutdown()


if __name__ == '__main__':
    try:
        main()
    except (ValueError, OSError, RuntimeError, ImportError, subprocess.SubprocessError) as exc:
        sys.exit('Atlas 硬件适配未完成：' + str(exc))
