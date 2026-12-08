import sys
import signal
import threading
import multiprocessing
import rclpy
from rclpy.executors import MultiThreadedExecutor
import time
import json
from autolife_robot_arm.motor_health_monitor import HeartbeatMonitor
from autolife_robot_arm.arm_vr_control_service import main as arm_main
from autolife_robot_arm.gv_vr_control_service import main as gv_main
from autolife_robot_arm import (
    ArmVrCmdHandler,
    GvVrCmdHandler,
    GvVrConstraintCmdHandler,
    CONTROL_CONFIG_PATH,
    PROGRAM_SETTINGS,
)
from autolife_robot_arm.utils import ControlState, SharedStateManager, cleanup_orphaned_shared_memory, ensure_manager_started
from autolife_robot_sdk.utils import RealtimeClock
import os


def main():
    """Main function to run ARM and GV services concurrently using threads"""
    # Set the start method to 'spawn' to avoid fork-related deadlocks
    # This is crucial when parent process has threads (e.g., from imported libraries)
    multiprocessing.set_start_method('spawn', force=True)

    print("Starting ARM and GV VR control services with threading...")

    # Clean up any orphaned shared memory segments from previous runs
    print("Cleaning up orphaned shared memory segments...")
    cleanup_orphaned_shared_memory()

    ros_domain_id = os.getenv("ROS_DOMAIN_ID", "0")
    robot_id = os.getenv("ROBOT_ID", "0")
    TOPIC_NODE_ID = f"{ros_domain_id}_{robot_id}"

    realtime_clock = RealtimeClock()

    # load config.json
    config = None
    with open(CONTROL_CONFIG_PATH) as f:
        config = json.load(f)

    # Ensure multiprocessing Manager is initialized early to avoid fallback locks
    if ensure_manager_started():
        print("Global Manager started for FastLock synchronization.")
    else:
        print("Warning: Could not start global Manager early; fallback locks may be used temporarily.")

    # Create shared state manager
    shared_state_manager = SharedStateManager(config)
    heartbeat_monitor = HeartbeatMonitor(shared_state_manager)
    heartbeat_protection_enabled = HeartbeatMonitor.is_heartbeat_protection_enabled()

    # Initialize with default state
    shared_state_manager.set_control_state(ControlState.ASYNC)

    # Shared shutdown events
    thread_shutdown_event = threading.Event()
    process_shutdown_event = multiprocessing.Event()
    arm_rclpy_init_event = threading.Event()
    gv_rclpy_init_event = threading.Event()

    # Track shutdown state to prevent multiple cleanup calls
    shutdown_in_progress = threading.Event()

    def run_health_monitor():
        """Run global heartbeat protection-state handling in the main process."""
        heartbeat_settings = PROGRAM_SETTINGS.get("app_settings", {}).get("heartbeat", {})
        check_interval = float(heartbeat_settings.get("protection_state_check_interval", 1.0))
        print("Health monitor thread starting...")
        try:
            while not thread_shutdown_event.wait(check_interval):
                heartbeat_monitor.handle_protection_state()
        except Exception as e:
            print(f"Health monitor error: {e}")
            import traceback
            traceback.print_exc()
            thread_shutdown_event.set()
            process_shutdown_event.set()
        finally:
            print("Health monitor thread exiting...")

    def run_arm_service():
        """Wrapper to run ARM service in a thread"""
        try:
            print("ARM service thread starting...")
            arm_main(arm_rclpy_init_event, thread_shutdown_event, process_shutdown_event, TOPIC_NODE_ID, config, shared_state_manager)
        except Exception as e:
            print(f"ARM service error: {e}")
            import traceback
            traceback.print_exc()
        finally:
            print("ARM service thread exiting...")
            if not thread_shutdown_event.is_set():
                thread_shutdown_event.set()
                process_shutdown_event.set()

    def run_gv_service():
        """Wrapper to run GV service in a thread"""
        try:
            print("GV service thread starting...")
            gv_main(gv_rclpy_init_event, thread_shutdown_event, process_shutdown_event, TOPIC_NODE_ID, config, shared_state_manager)
        except Exception as e:
            print(f"GV service error: {e}")
            import traceback
            traceback.print_exc()
        finally:
            print("GV service thread exiting...")
            if not thread_shutdown_event.is_set():
                thread_shutdown_event.set()
                process_shutdown_event.set()

    # Create threads for both services
    health_thread = None
    if heartbeat_protection_enabled:
        health_thread = threading.Thread(target=run_health_monitor, name="HealthMonitorThread", daemon=False)
    arm_thread = threading.Thread(target=run_arm_service, name="ArmVRServiceThread", daemon=False)
    gv_module_enabled = any(m.startswith("mod_motor_gv") for m in config.get('ENABLED_MODULES', []))
    gv_thread = threading.Thread(target=run_gv_service, name="GVVRServiceThread", daemon=False) if gv_module_enabled else None
    # Initialize variables before using them in cleanup function - use a state dict to avoid scope issues
    ros_state = {
        'node': None,
        'arm_vr_service': None,
        'gv_vr_service': None,
        'ros_spin_thread': None
    }

    # Start both services
    if health_thread:
        print("Starting health monitor thread...")
        health_thread.start()
    else:
        print("Heartbeat protection disabled; skipping health monitor thread.")

    print("Starting ARM VR service thread...")
    arm_thread.start()

    if gv_thread:
        print("Starting GV VR service thread...")
        gv_thread.start()
    else:
        print("mod_motor_gv not in ENABLED_MODULES; skipping GV service thread.")
        gv_rclpy_init_event.set()  # 防止下方初始化等待 60s 超时

    # Wait for both services to initialize
    print("Waiting for services to initialize...")
    start_time = realtime_clock.now()
    while (not arm_rclpy_init_event.is_set() or not gv_rclpy_init_event.is_set()) and not thread_shutdown_event.is_set():
        if realtime_clock.now() - start_time > 60:  # 60 second timeout
            print("Service initialization timeout!")
            thread_shutdown_event.set()
            process_shutdown_event.set()
            break
        time.sleep(0.1)

    if thread_shutdown_event.is_set():
        print("Shutdown requested during initialization, exiting...")
        if health_thread and health_thread.is_alive():
            health_thread.join(timeout=5)
        if arm_thread.is_alive():
            arm_thread.join(timeout=5)
        if gv_thread and gv_thread.is_alive():
            gv_thread.join(timeout=5)
        return

    def cleanup_and_shutdown():
        """Centralized cleanup function"""
        if shutdown_in_progress.is_set():
            return  # Prevent multiple cleanup calls

        shutdown_in_progress.set()
        print("Starting graceful shutdown...")

        if ros_state.get('sync_exit'):
            try:
                ros_state['sync_exit']('vendor service shutting down')
            except Exception as exc:
                print(f'Independent session cleanup failed: {exc}')

        # Set shutdown flag first
        thread_shutdown_event.set()
        process_shutdown_event.set()

        if ros_state.get('executor'):
            ros_state['executor'].shutdown(timeout_sec=2.0)

        # Shutdown ROS first
        if rclpy.ok():
            print("Shutting down ROS...")
            rclpy.shutdown()

        # Wait for ROS spin thread
        if ros_state['ros_spin_thread'] and ros_state['ros_spin_thread'].is_alive():
            print("Waiting for ROS spin thread...")
            ros_state['ros_spin_thread'].join(timeout=5)
            if ros_state['ros_spin_thread'].is_alive():
                print("ROS spin thread did not exit gracefully")

        # Cleanup ROS resources
        if ros_state['arm_vr_service']:
            del ros_state['arm_vr_service']
        if ros_state['gv_vr_service']:
            del ros_state['gv_vr_service']
        if ros_state['node']:
            try:
                ros_state['node'].destroy_node()
            except Exception as e:
                print(f"Error destroying node: {e}")

        # Wait for service threads with timeout
        print("Waiting for service threads to finish...")

        if health_thread and health_thread.is_alive():
            health_thread.join(timeout=5)
            if health_thread.is_alive():
                print("Warning: health monitor thread did not exit gracefully")

        if arm_thread.is_alive():
            arm_thread.join(timeout=10)
            if arm_thread.is_alive():
                print("Warning: ARM thread did not exit gracefully")

        if gv_thread and gv_thread.is_alive():
            gv_thread.join(timeout=10)
            if gv_thread.is_alive():
                print("Warning: GV thread did not exit gracefully")

        # Close shared state manager to clean up shared memory
        print("Cleaning up shared state manager...")
        try:
            shared_state_manager.close()
            print("Shared state manager closed successfully")
        except Exception as e:
            print(f"Error closing shared state manager: {e}")

        # Final cleanup of any remaining orphaned shared memory
        print("Final cleanup of orphaned shared memory...")
        cleanup_orphaned_shared_memory()

        print("All services shutdown complete.")

    # Initialize main ROS node
    rclpy.init()

    try:
        import sys
        sys.path.insert(0, '/home/ubuntu/ros2_ws/arm_extension')
        from autolife343_ext.migration_sync_bridge import install as install_sync_bridge
        install_sync_bridge(ros_state, shared_state_manager, config, TOPIC_NODE_ID)
        gv_control_mode = PROGRAM_SETTINGS["app_settings"]["robot_control_settings"]["vr_gv_control_mode"]

        if gv_control_mode == "velocity":
            print("Initializing GV VR Command Handler for velocity control...")
            ros_state['gv_vr_service'] = GvVrCmdHandler(ros_state['node'], TOPIC_NODE_ID, PROGRAM_SETTINGS, config, shared_state_manager)
        elif gv_control_mode == "constraint":
            print("Initializing GV VR Constraint Command Handler for constraint control...")
            ros_state['gv_vr_service'] = GvVrConstraintCmdHandler(ros_state['node'], TOPIC_NODE_ID, PROGRAM_SETTINGS, config, shared_state_manager)
        else:
            print(f"Invalid GV control mode in settings: {gv_control_mode}, Initializing GV VR Command Handler for velocity control...")
            ros_state['gv_vr_service'] = GvVrCmdHandler(ros_state['node'], TOPIC_NODE_ID, PROGRAM_SETTINGS, config, shared_state_manager)
        
        ros_state['executor'] = MultiThreadedExecutor(num_threads=2)
        ros_state['executor'].add_node(ros_state['node'])

        def spin_ros_node():
            """ROS node spinning with shutdown handling"""
            try:
                while not thread_shutdown_event.is_set() and rclpy.ok():
                    ros_state['executor'].spin_once(timeout_sec=0.1)
            except Exception as e:
                print(f"ROS spin error: {e}")
            finally:
                print("ROS spin thread exiting...")

        ros_state['ros_spin_thread'] = threading.Thread(target=spin_ros_node, name="RosSpinThread", daemon=False)
        ros_state['ros_spin_thread'].start()

    except Exception as e:
        print(f"Error initializing VR services: {e}")
        import traceback
        traceback.print_exc()
        thread_shutdown_event.set()
        process_shutdown_event.set()
        # Early return if initialization fails
        if rclpy.ok():
            rclpy.shutdown()
        return

    def signal_handler(sig, frame):
        print(f"Main coordinator received signal {sig}, shutting down all services...")
        cleanup_and_shutdown()
        sys.exit(0)

    # Set up signal handlers
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    try:
        print("Both services started successfully. Press Ctrl+C to stop.")

        # Monitor both threads
        monitor_counter = 0
        while not thread_shutdown_event.is_set():
            time.sleep(0.1)
            monitor_counter += 1

            # Print status every 100 iterations (10 seconds)
            if monitor_counter % 100 == 0:
                print("Services are running... (press Ctrl+C to stop)")

            # Check if any thread died unexpectedly
            if not arm_thread.is_alive():
                print("ARM service thread died unexpectedly!")
                thread_shutdown_event.set()
                process_shutdown_event.set()
                break

            if gv_thread and not gv_thread.is_alive():
                print("GV service thread died unexpectedly!")
                thread_shutdown_event.set()
                process_shutdown_event.set()
                break

            if ros_state['ros_spin_thread'] and not ros_state['ros_spin_thread'].is_alive():
                print("ROS spin thread died unexpectedly!")
                thread_shutdown_event.set()
                process_shutdown_event.set()
                break

            if health_thread and not health_thread.is_alive():
                print("Health monitor thread died unexpectedly!")
                thread_shutdown_event.set()
                process_shutdown_event.set()
                break

    except KeyboardInterrupt:
        print("KeyboardInterrupt received")
    except Exception as e:
        print(f"Main coordinator error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        # Ensure cleanup happens
        cleanup_and_shutdown()


if __name__ == "__main__":
    main()
