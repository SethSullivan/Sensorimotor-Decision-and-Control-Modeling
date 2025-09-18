class Net(nn.Module):
    def __init__(self, input_dim,  num_muscles, arm,
                 timesteps, num_targets, num_epochs, 
                 num_neurons = 100, neural_noise=0.005, muscle_noise=0.005):
        super(Net, self).__init__()
        
        self.input_dim = input_dim
        self.num_neurons = num_neurons
        self.num_muscles = num_muscles
        self.arm = arm
        self.timesteps = timesteps
        self.n_timesteps = len(self.timesteps)
        self.num_epochs = num_epochs 
        
        self.num_hand_states  = 4
        self.num_joint_states = 4
        self.num_targets      = num_targets
        self.num_neurons      = num_neurons
        
        self.muscle_activity   = torch.zeros((self.n_timesteps, self.num_muscles))
        self.hand_states       = torch.zeros((self.n_timesteps, self.num_hand_states))
        self.joint_states      = torch.zeros((self.n_timesteps, self.num_joint_states))
        
        # self.pfc    = nn.Linear(input_dim, num_neurons)
        # self.pmd    = nn.Linear(num_neurons, num_neurons)
        self.m1     = nn.Linear(input_dim, num_neurons)
        self.muscle = nn.Linear(num_neurons, num_muscles)
        self.layers = [self.m1, self.muscle]
        # Initialize weights
        torch.nn.init.xavier_uniform_(self.m1.weight, gain=1.0)
        torch.nn.init.xavier_uniform_(self.muscle.weight, gain=1.0) 
        
        self.store_network_inputs     = torch.empty((self.num_epochs, self.n_timesteps, self.input_dim), dtype=torch.float)
        self.store_inplayer_activity  = torch.empty((self.num_epochs, self.n_timesteps, self.num_neurons), dtype=torch.float)
        self.store_outplayer_activity = torch.empty((self.num_epochs, self.n_timesteps, self.num_neurons), dtype=torch.float)
        
        self.store_joint_state       = torch.empty((self.num_epochs, self.n_timesteps,self.num_joint_states), dtype=torch.float)
        self.store_outputs           = torch.empty((self.num_epochs, self.n_timesteps, self.num_muscles+self.num_hand_states), dtype=torch.float)

    def forward(self, desired_target):
        # So we're getting different neural activation patterns 
        # hand_states = torch.zeros((len(self.timesteps), self.num_hand_states))
        
        self.joint_states[0]   = self.init_joint_state

        for i in range(self.n_timesteps-1):
            # Get hand position from joint position 
            self.hand_states[i,:] = self.arm.joint_to_hand(self.joint_states)[i]
            hand_feedback = desired_target - self.hand_states[i,:2] # want sensory input to include the difference vector
            vel_feedback = self.hand_states[i,2:]
            sensory_input = torch.cat((hand_feedback, vel_feedback, self.muscle_activity[i]))
            
            # x = self.pfc(sensory_input)
            # x = F.tanh(x) # Tanh, allowing negatives
            
            # x = self.pmd(x)
            # x = F.tanh(x)
            
            x = self.m1(sensory_input)
            x = F.tanh(x)
            
            x = self.muscle(x)
            self.muscle_activity[i,:] = F.relu(x) # relu doesn't allow negatives, meaning muscles can't push (only pull)
            
            # Get new joint states given the control signal
            self.joint_states[i+1,:] = self.arm.forward(self.joint_states[i], self.muscle_activity[i,:])
        
        self.hand_states = self.arm.joint_to_hand(self.joint_states)
        self.muscle_activity[-1] = self.muscle_activity[-2]
        outputs = torch.cat((self.hand_states[:], self.muscle_activity),1)
        
        self.store_outputs[self.current_epoch, :, :] = outputs
        
        return outputs
    
    def set_current_epoch(self, i):
        self.current_epoch = i
    
    def set_init_joint_state(self, joint_state):
        self.init_joint_state = joint_state
        
def get_loss(states, final_target_position):
  
  ''' 
  This returns a torch tensor so I can run .backward() on it
  '''
  position_feedback = states[:,:2]
  velocity_feedback = states[:,2:4]
  muscle_feedback   = states[:,4:]
  
  w_pos = 10
  w_vel = 1
  w_muscle = 0.0001
  print("final state", states[-1])
  print("final target position", final_target_position)
  loss = torch.sum(
      torch.tensor([
        w_pos*torch.linalg.norm(torch.abs(position_feedback[-2] - final_target_position)),
        # w_vel*torch.sum(abs(velocity_feedback[-2])), # sum over x and y
        # w_muscle*torch.sum(abs(muscle_feedback)) 
        ], 
        requires_grad=True
    )
  )
  return loss