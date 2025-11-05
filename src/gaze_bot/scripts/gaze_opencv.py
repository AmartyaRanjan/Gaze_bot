#!/usr/bin/env python3
import cv2
import rospy
import time
from geometry_msgs.msg import Twist
from sensor_msgs.msg import LaserScan

# --- Global obstacle flags ---
obstacle_dir = {"forward": False, "backward": False, "left": False, "right": False}
obstacle_threshold = 0.5  # meters

def scan_callback(msg):
    global obstacle_dir
    ranges = list(msg.ranges)
    total_samples = len(ranges)

    def min_in_sector(start_angle, end_angle):
        start_i = int((start_angle + 360) % 360 / 360.0 * total_samples)
        end_i = int((end_angle + 360) % 360 / 360.0 * total_samples)
        if start_i <= end_i:
            sector = ranges[start_i:end_i]
        else:
            sector = ranges[start_i:] + ranges[:end_i]
        valid = [r for r in sector if r > 0]
        return min(valid) if valid else 999

    front_min = min_in_sector(-45, 45)
    back_min = min_in_sector(135, 225)
    left_min = min_in_sector(45, 135)
    right_min = min_in_sector(225, 315)

    obstacle_dir["forward"] = (front_min < obstacle_threshold)
    obstacle_dir["backward"] = (back_min < obstacle_threshold)
    obstacle_dir["left"] = (left_min < obstacle_threshold)
    obstacle_dir["right"] = (right_min < obstacle_threshold)

def main():
    rospy.init_node('gaze_opencv', anonymous=True)
    pub = rospy.Publisher('/cmd_vel', Twist, queue_size=10)
    rospy.Subscriber('/scan', LaserScan, scan_callback)

    # --- Webcam setup ---
    cap = cv2.VideoCapture(0, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FPS, 10)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 320)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 240)
    if not cap.isOpened():
        rospy.logerr("❌ Could not open webcam.")
        return

    # --- Haar Cascade ---
    cascade_path = "/usr/share/opencv4/haarcascades/haarcascade_frontalface_default.xml"
    face_cascade = cv2.CascadeClassifier(cascade_path)
    if face_cascade.empty():
        rospy.logerr("❌ Could not load Haar Cascade file")
        return

    screen_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    screen_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    center_x, center_y = screen_w // 2, screen_h // 2
    max_speed = 0.5
    dead_zone = 60

    last_face_time = time.time()
    failsafe_timeout = 2.0
    current_cmd = "STOP"
    rate = rospy.Rate(10)

    while not rospy.is_shutdown():
        start_time = time.time()
        ret, frame = cap.read()
        if not ret:
            rospy.logwarn("⚠️ Frame grab failed.")
            continue

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.1, 3)
        twist = Twist()

        if len(faces) > 0:
            (x, y, fw, fh) = faces[0]
            face_cx = x + fw // 2
            face_cy = y + fh // 2
            cv2.rectangle(frame, (x, y), (x+fw, y+fh), (0, 255, 0), 2)

            dx = face_cx - center_x
            dy = face_cy - center_y
            distance = (dx**2 + dy**2) ** 0.5
            max_dist = max(center_x, center_y)
            speed = min(max_speed, (distance / max_dist) * max_speed)

            if distance < dead_zone:
                twist.linear.x = 0.0
                twist.angular.z = 0.0
                current_cmd = "STOP"
            else:
                # Direction decision
                if abs(dx) > abs(dy):
                    if dx > 0:
                        if obstacle_dir["right"]:
                            current_cmd = "OBSTACLE RIGHT"
                        else:
                            twist.angular.z = -speed
                            current_cmd = "RIGHT"
                    else:
                        if obstacle_dir["left"]:
                            current_cmd = "OBSTACLE LEFT"
                        else:
                            twist.angular.z = speed
                            current_cmd = "LEFT"
                else:
                    if dy > 0:
                        if obstacle_dir["backward"]:
                            current_cmd = "OBSTACLE BACK"
                        else:
                            twist.linear.x = -speed
                            current_cmd = "BACKWARD"
                    else:
                        if obstacle_dir["forward"]:
                            current_cmd = "OBSTACLE FRONT"
                        else:
                            twist.linear.x = speed
                            current_cmd = "FORWARD"

            if "OBSTACLE" not in current_cmd:
                pub.publish(twist)
            else:
                twist.linear.x = 0.0
                twist.angular.z = 0.0
                pub.publish(twist)

            last_face_time = time.time()

        else:
            if time.time() - last_face_time > failsafe_timeout:
                twist.linear.x = 0.0
                twist.angular.z = 0.0
                pub.publish(twist)
                current_cmd = "NO FACE"

        # --- HUD Overlay ---
        fps = int(1.0 / (time.time() - start_time + 1e-6))
        mode = "GAZE" if len(faces) > 0 else "STOPPED"
        cv2.circle(frame, (center_x, center_y), dead_zone, (0, 0, 255), 2)
        cv2.putText(frame, f"MODE: {mode}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(frame, f"CMD: {current_cmd}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.putText(frame, f"FPS: {fps}", (10, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

        if current_cmd == "NO FACE":
            cv2.putText(frame, "⚠️ FACE LOST - AUTO STOP", (10, 120),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        if "OBSTACLE" in current_cmd:
            cv2.putText(frame, f"🚧 {current_cmd} - AUTO STOP", (10, 150),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

        cv2.imshow("Gaze Control + Full Obstacle Failsafe", frame)

        if cv2.waitKey(1) & 0xFF == 27:
            break
        rate.sleep()

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()

