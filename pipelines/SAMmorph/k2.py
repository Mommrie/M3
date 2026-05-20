import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist

class RelayNode(Node):
    def __init__(self):
        super().__init__('relay_node')
        self.cmd_vel_subscriber = self.create_subscription(
            Twist,
            '/turtle1/cmd_vel',
            self.cmd_vel_callback,
            10
        )
        self.cmd_vel_publisher = self.create_publisher(Twist, '/turtle2/cmd_vel', 10)

    def cmd_vel_callback(self, msg):
        self.cmd_vel_publisher.publish(msg)

def main(args=None):
    rclpy.init(args=args)
    relay_node = RelayNode()
    rclpy.spin(relay_node)
    relay_node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()