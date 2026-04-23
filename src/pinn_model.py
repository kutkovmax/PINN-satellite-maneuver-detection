import torch
import torch.nn as nn
import torch.nn.functional as F

class PINN_LSTM(nn.Module):
    """
    Physics-Informed Neural Network using LSTM architecture.
    Упрощенная версия: использует только mean_motion (n).
    
    Args:
        input_size (int): Number of input features (default: 1, usually time).
        hidden_size (int): Number of units in LSTM hidden layer.
        num_layers (int): Number of LSTM layers.
    """
    def __init__(self, input_size=3, hidden_size=32, num_layers=1):
        super(PINN_LSTM, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        # Simple 1-layer LSTM for Pure Data Test (input_size=3)
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1) # Output только n (mean_motion)
        
    def forward(self, x):
        """
        Forward pass through the network.
        
        Args:            x (torch.Tensor): Input sequence of shape (batch, seq_len, input_size).
            
        Returns:
            torch.Tensor: Predicted mean motion for each step in the sequence.
        """
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        
        out, _ = self.lstm(x, (h0, c0))
        out = self.fc(out)
        return out

def compute_physics_loss(model, x, t_scaler_scale, scalers, physics_targets):
    """
    Computes the physics-informed loss component for mean_motion (n) only.
    
    Args:
        model (nn.Module): The PINN-LSTM model.
        x (torch.Tensor): Input sequence with requires_grad=True.
        t_scaler_scale (float): Time scaling factor.
        scalers (dict): Scaling factors for n.
        physics_targets (dict): Theoretical derivatives {dn_dt_phys}.
        
    Returns:
        torch.Tensor: Physics loss for mean motion only.
    """
    # x: [batch, seq_len, 1]
    y_pred = model(x) # [batch, seq_len, 1] -> только n
    
    n_pred = y_pred[:, :, 0:1]
    
    def get_grad(output, inputs):
        return torch.autograd.grad(
            outputs=output, 
            inputs=inputs, 
            grad_outputs=torch.ones_like(output),
            create_graph=True,
            retain_graph=True,
            only_inputs=True
        )[0]

    # Derivative with respect to time (x)
    dn_dt_norm = get_grad(n_pred, x)
    
    # Compute target dn/dt in normalized units
    # dn/dt_phys is in rev/day per day.
    # We need dn_norm / dt_norm, where t_norm is in seconds/t_scale.
    # dt_norm = (dt_days * 86400) / t_scale
    # dn_dt_norm_target = (dn_dt_phys / 86400) * (t_scale / n_scale)
    dn_dt_norm_target = physics_targets['n'].view(-1, 1) * (t_scaler_scale / (86400.0 * scalers['n']))
    
    # Last time step: Take only the gradient with respect to TIME (first feature)
    # dn_dt_norm has shape [batch, seq, 2] if input has 2 features
    dn_dt_norm_last = dn_dt_norm[:, -1, 0:1] # Get only gradient w.r.t t_norm
    
    # Physics loss in normalized space
    loss_n = F.mse_loss(dn_dt_norm_last, dn_dt_norm_target)
    
    return torch.log(1 + loss_n)

if __name__ == "__main__":
    # Test model
    model = PINN_LSTM()
    test_input = torch.randn(8, 15, 1, requires_grad=True)
    output = model(test_input)
    print(f"Output shape: {output.shape}") # Expected [8, 1]
    
    # Test params count
    params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {params}") # Expected < 10,000
