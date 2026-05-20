import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
import time

class EightShape(Node):
    def __init__(self):
        super().__init__('eight_shape')
        self.publisher = self.create_publisher(Twist, '/turtle1/cmd_vel', 10)
        self.timer = self.create_timer(0.1, self.move)

        self.linear_speed = 1.0
        self.angular_speed = 1.0
        self.state = 0
        self.time_start = time.time()

    def move(self):
        twist = Twist()
        elapsed_time = time.time() - self.time_start

        if elapsed_time < 10:
            twist.linear.x = self.linear_speed
            twist.angular.z = self.angular_speed
        elif elapsed_time < 20:
            twist.linear.x = self.linear_speed
            twist.angular.z = -self.angular_speed
        else:
            self.time_start = time.time()

        self.publisher.publish(twist)

def main(args=None):
    rclpy.init(args=args)
    eight_shape = EightShape()
    rclpy.spin(eight_shape)
    eight_shape.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()