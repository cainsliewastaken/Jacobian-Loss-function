import torch
import torch.nn.functional as F
import torch.nn as nn


class Jacobain_Loss_Multistep(nn.Module):
   """This module trains a network to have a more diffusive jacobian.
      This is done by minimizing both the single timestep error and the jvp of the previous timestep's errors. 
      This version calculates and acumulates gradients at every timestep, without propagating gradients between timesteps. 
      Backpropagation is computed inside this function, do not backpropagate outside this funciton as the compute graph gets cleared by design. 
      Args:
      model: pytorch module containing the pushforward operator
      batch_time: the number of timesteps the input contains during training
      loss_fn: The funciton to be minimzed, in almost all cases this is Frobenius norm or the Fourier transform of the Frobenius norm. 
   """
   def __init__(self, model, batch_time, loss_fn):
        super().__init__()
        self.model = model
        self.batch_time = batch_time
        self.loss_fn = loss_fn

   def forward(self, batch):        
      '''
      batch has shape [batch_size, timestep, ...]
      '''
      net_out = self.model(batch[:,0])
      epsilon_vec = net_out - batch[:,1]       
      loss = self.loss_fn(epsilon_vec)
      e_vec = epsilon_vec
      for i in range(1, self.batch_time-1):
         e_vec_detach = e_vec.clone().detach()
         net_out, e_vec_out = torch.func.jvp(self.model, (batch[:,i],), (e_vec_detach,))
         epsilon_vec = net_out - batch[:,i+1]
         loss = self.loss_fn(epsilon_vec) + self.loss_fn(e_vec_out + epsilon_vec)
         loss.backward()
         e_vec = e_vec_out + epsilon_vec
      return loss
   
