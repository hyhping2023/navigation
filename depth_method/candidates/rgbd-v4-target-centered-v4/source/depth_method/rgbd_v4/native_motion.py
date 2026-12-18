"""Isaac sensor boundary; deliberately exports no world pose or orientation."""
import numpy as np

class NativeMotionSensors:
    def __init__(self,base,robot,dofs):
        import omni.kit.app
        manager=omni.kit.app.get_app().get_extension_manager()
        manager.set_extension_enabled_immediate('isaacsim.sensors.experimental.physics',True)
        from isaacsim.sensors.experimental.physics import IMU,IMUSensor
        self.sensor=IMUSensor(IMU.create(base+'/NavigationIMU',translations=np.array([[0.,0.,0.]])))
        self.robot=robot;self.dofs=dofs;self.rows=[];self.last_time=-float('inf');self.offset=None;self.latest=None

    def sample(self,task_time):
        reading=self.sensor.get_sensor_reading()
        if not reading.is_valid:return
        if self.offset is None:self.offset=float(reading.time)-task_time
        stamp=float(reading.time)-self.offset
        if stamp<=self.last_time+1e-9:return
        wheels=self.robot.get_dof_positions(dof_indices=self.dofs)
        if hasattr(wheels,'numpy'):wheels=wheels.numpy()
        wheels=np.asarray(wheels).reshape(-1)
        self.rows.append(dict(time_s=stamp,
            gyro_rad_s=[float(reading.angular_velocity_x),float(reading.angular_velocity_y),float(reading.angular_velocity_z)],
            accel_m_s2=[float(reading.linear_acceleration_x),float(reading.linear_acceleration_y),float(reading.linear_acceleration_z)],
            wheel_positions_rad=wheels.tolist(),valid=True,source='imu_sensor_and_joint_encoders'))
        self.last_time=stamp
        self.latest=self.rows[-1]

    def consume(self):
        result=tuple(self.rows);self.rows=[];return result

    def feedback(self):
        rates=self.robot.get_dof_velocities(dof_indices=self.dofs)
        if hasattr(rates,'numpy'):rates=rates.numpy()
        linear=float(np.asarray(rates).mean()*.06493695735931398)
        return abs(linear),0. if self.latest is None else self.latest['gyro_rad_s'][2]
