# ML-CARP V3.0 Hardware Preparation

Validation date: December 22, 2026

## Platform

- Hiwonder MentorPi M1
- Raspberry Pi 5, 8 GB RAM
- ROS2 Humble in Docker
- Mecanum chassis

## Configuration corrections

- Camera: aurora -> usb_cam
- LiDAR: MS200 -> sclidar
- Desktop chassis configuration corrected to MentorPi_Mecanum
- Configuration backups created before modification
- Automatic sensor startup verified after reboot

## Verified sensor performance

| Sensor | Observed result |
|---|---|
| LiDAR | 10.046 Hz after reboot |
| LiDAR angular coverage | 360 degrees |
| LiDAR measurement positions | 400 |
| LiDAR valid returns | 393/400 (98.25%) in test scan |
| Camera resolution | 640 x 480 |
| Camera rate | 15.766 FPS after reboot |
| Filtered odometry | 30.004 Hz |
| Raw IMU | 48.207 Hz |
| Filtered IMU | 48.688 Hz |
| Battery telemetry | Available |
| TF transformations | Available |
| Live video | Verified by physical hand movement |

## Video streaming

The factory video server on port 8080 did not display images.
A custom Python ROS2-to-MJPEG bridge on port 8081 successfully
displayed live video in the Windows browser.

## Research readiness

Hardware communication and sensor acquisition are verified.
The system is ready for read-only observation adapter development.

## Remaining limitations

- Camera focus and intrinsic calibration
- LiDAR physical distance and orientation calibration
- Long-duration sensor reliability testing
- Automatic startup and stale-frame detection for video bridge
- Motor control and emergency stopping validation
- Physical recovery model calibration

Autonomous movement remains disabled.
