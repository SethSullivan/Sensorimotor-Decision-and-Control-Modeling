# Complex muscle activation dynamics mapping to torque
# ! Storing these if I want to do a more accurate muscle activation method




class Arm:
    def __init__(self, dh=0.01, num_targets=2, device="cpu"):
        # fixed Monkey arm parameters (1=shoulder; 2=elbow) (refer to Lillicrap et al 2013, Li&Todorov2007)
        self.i1 = torch.tensor([0.025]).to(device) # kg*m**2 shoulder inertia
        self.i2 = torch.tensor([0.045]).to(device) # kg*m**2 elbow inertia
        self.m1 = torch.tensor([0.2108]).to(device) # kg mass of shopulder link
        self.m2 = torch.tensor([0.1938]).to(device) # kg mass of elbow link
        self.l1 = torch.tensor([0.195]).to(device) # meter, altered from lillicrap
        self.l2 = torch.tensor([0.284]).to(device) # meter
        self.s1 = torch.tensor([0.0749]).to(device)
        self.s2 = torch.tensor([0.0757]).to(device)
        # fixed joint-friction
        self.b11 = torch.tensor([0.5]).to(device) # Could use low values like 0.05 also
        self.b22 = torch.tensor([0.5]).to(device) # Could use low values like 0.05 also
        self.b21 = torch.tensor([0.1]).to(device) # Could use low values like 0.02 - 0.05 also
        self.b12 = torch.tensor([0.1]).to(device) # Could use low values like 0.02 - 0.05 also
        self.B = torch.tensor([
            [self.b11, self.b12],
            [self.b21, self.b22]
        ])
        # inertial matrix tmp vars
        self.a1_M = (self.i1 + self.i2) + (self.m2 * self.l1**2)
        self.a2_M = self.m2 * self.l1 * self.s2
        self.a3_M = self.i2

        # Moment arm param in centimeters, but it can be directly used with this code...
        # ...as the scaling can be assumed to happen at the output layer (1 a.u = 100N force)
        self.moment_arm = torch.tensor([[2.0, -2.0, 0.0, 0.0, 1.50, -2.0], 
                                        [0.0, 0.0, 2.0, -2.0, 2.0, -1.50]]).to(device) 
        
        #* Normalization and Constants for Force_Length and Force_Velocity
        # Muscle Angle Normalization
        self.theta0 = 0.0175*torch.tensor([[15.0, 4.88, 0.00, 0.00, 4.5, 2.12], 
                                           [0.00, 0.00, 80.86, 109.32, 92.96, 91.52]]).to(device)
        # Muscle Length Normalization factor
        self.L0 = torch.tensor([[7.32, 3.26, 6.4, 4.26, 5.95, 4.04]]).to(device) # in centimeters but ( self.M / self.L0 ) ratio will be unaffected as self.moment_arm is in centimeters too
        
        self.beta = 1.55
        self.omega = 0.81
        self.rho = 2.12
        self.Vmax = -7.39
        self.cv0 = -3.21
        self.cv1 = 4.17
        self.bv = 0.62
        self.av0 = -3.12
        self.av1 = 4.21
        self.av2 = -2.67

        
        self.dh = dh # time-step of dynamics
        self.num_targets = num_targets
        # self.cur_j_state = torch.zeros(self.num_targets, 4).to(device) # 4 states (theta1, theta2, theta1d, theta2d)
        self.FV = torch.zeros((1,6)).to(device) # 6 muscles
        self.x = torch.zeros((4,1))
    
    def get_inertia_matrix(self, theta2) -> torch.Tensor:
        '''
        Inertia matrix 
        '''
        m11 = self.a1_M + 2 * self.a2_M * theta2
        m12 = self.a3_M + self.a2_M * theta2
        m21 = self.a3_M + self.a2_M * theta2
        m22 = self.a3_M
        ans = torch.tensor([
            [m11, m12],
            [m21, m22],
            
        ])
        return ans
    
    def get_coriolis_matrix(self, theta2, theta1_d, theta2_d):
        c1 = -theta2_d * (2*theta1_d + theta2_d)
        c2 = theta2_d**2
        ans = torch.cat((c1.unsqueeze(0),c2.unsqueeze(0)),0) * self.a2_M * torch.sin(theta2)
        
        return ans.unsqueeze(1)
    
    def get_muscle_dynamics(self, theta1, theta2, theta1_d, theta2_d):
        length = (
            1 +
            (self.moment_arm[0]*(self.theta0[1] - theta1))/self.L0 + 
            (self.moment_arm[1]*(self.theta0[0] - theta2))/self.L0
        ) 
        velocity = (
            (self.moment_arm[0]*theta1_d)/self.L0 + 
            (self.moment_arm[1]*theta2_d)/self.L0
        )
        F_L = torch.exp(-torch.abs((length**self.beta - 1)/self.omega))
        F_V = self.FV.clone()
        for i in range(0, 6):
            vel_i = velocity[:, i]
            len_i = length[:,i]
            F_V[:,i] = (self.Vmax - vel_i)/(self.Vmax + vel_i*(self.cv0 + self.cv1*len_i))
            F_V[:,i] = (self.bv - vel_i*(self.av0+self.av1*len_i+self.av2*len_i**2))/(self.bv + vel_i)
        return F_L, F_V
    
    def get_tension(self, a, l, v):
        ''' 
        a: muscle activation
        l: length of muscle
        v: velocity of muscle
        
        This is more complex, from Todorov... Lillicrap 2013 just did simplified linear activation
        '''
        
        N_f = 2.11 + 4.16*(1/l - 1)
        A = 1 - torch.exp(-(a/(0.56*N_f))**N_f)
        F_L = torch.exp(-torch.abs((l**self.beta - 1)/self.omega))
        
        if v <= 0:
            F_V = (self.Vmax - v)/(self.Vmax + (self.cv0 + self.cv1)*v)
        else:
            F_V= (self.bv - (self.av0 + self.av1*l - self.av2*(l**2))*v)/(self.bv + v)
            F_P = -0.02*torch.exp(13.8 - 18.7*l)
    
        return A*(F_L * F_V + F_P)
    
    def get_torque(self, theta_vec, theta_dot_vec, a):
        '''
        UNUSED, can do more accurate muscle modeling w/ get_tension if needed
        '''
        length = (
            1 +
            (self.moment_arm[0]*(self.theta0[2] - theta_vec[0]))/self.L0 + 
            (self.moment_arm[1]*(self.theta0[1] - theta_vec[1]))/self.L0
        ) 
        velocity = (
            (self.moment_arm[0]*theta_dot_vec[0])/self.L0 + 
            (self.moment_arm[1]*theta_dot_vec[1])/self.L0
        )
        
        
        T = self.get_tension(a, length, velocity)
        ans = self.moment_arm*T
        return ans
        
    def joint_to_hand(self, x):
        ''' 
        x: joint_states (theta1, theta2, theta1d, theta2d)
        '''
        
        theta1 = x[:, 0].clone().unsqueeze(1)
        theta2 = x[:, 1].clone().unsqueeze(1)
        theta1d = x[:, 2].clone().unsqueeze(1)
        theta2d = x[:, 3].clone().unsqueeze(1)

        x = self.l1*torch.cos(theta1) + self.l2*torch.cos(theta1 + theta2)
        y = self.l1*torch.sin(theta1) + self.l2*torch.sin(theta1 + theta2)
        xd = -theta1d*(self.l1*torch.sin(theta1) + self.l2*torch.sin(theta1 + theta2)) + theta2d*(-self.l2*torch.sin(theta1 + theta2)) 
        yd = -theta1d*(self.l1*torch.cos(theta1) + self.l2*torch.cos(theta1 + theta2)) + theta2d*(-self.l2*torch.cos(theta1 + theta2)) 
        
        return torch.cat((x,y,xd,yd,),1)
        
    def forward(self, x, u):
        '''  
        1. 
        '''
        theta1, theta2 = x[:2]
        theta1_d, theta2_d = x[2:4]
        
        #* Get nonlinear muscle activation using simplified force length and force velocity
        FL,FV = self.get_muscle_dynamics(theta1, theta2, theta1_d, theta2_d)
        mus_act = FL * FV * u
        
        #* Transform activation to torque, simplified... Todorov does the complex Tension calculation that I haven't implemented        
        self.torque = torch.mm(self.moment_arm, mus_act.transpose(0,1))
        # self.torque = self.torque.transpose(0,1)        
        
        #* Get arm dynamics
        xdot = self.arm_dynamics(x,self.torque)
        
        x_next = x.unsqueeze(1) + self.dh*xdot
        return x_next.squeeze()
    
    def arm_dynamics(self, x, u):
        theta1,theta2 = x[:2]
        theta_dot_vec = x[2:4]
        theta1_d, theta2_d = theta_dot_vec
        I = self.get_inertia_matrix(theta2=theta2)
        C = self.get_coriolis_matrix(theta2=theta2, theta1_d=theta1_d, theta2_d=theta2_d)
        
        #* Calculate theta ddot
        torque_forces = u - C - torch.mm(self.B,theta_dot_vec.unsqueeze(1))
        theta_ddot = torch.mm(torch.linalg.inv(I), torque_forces)

        xdot = torch.cat((theta_dot_vec.unsqueeze(1), theta_ddot),0)
        return xdot
        
        
        
        