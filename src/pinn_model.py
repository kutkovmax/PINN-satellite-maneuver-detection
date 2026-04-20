import torch
import torch.nn as nn
import torch.nn.functional as F

class PINN_LSTM(nn.Module):
    """
    Physics-Informed Neural Network using LSTM architecture.
    
    Args:
        input_size (int): Number of input features (default: 1, usually time).
        hidden_size (int): Number of units in LSTM hidden layer.
        num_layers (int): Number of LSTM layers.
    """
    def __init__(self, input_size=1, hidden_size=16, num_layers=1):
        super(PINN_LSTM, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 3) # Output is [n, e, i]
        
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
    Computes the physics-informed loss component for n, e, and i.
    
    Args:
        model (nn.Module): The PINN-LSTM model.
        x (torch.Tensor): Input sequence with requires_grad=True.
        t_scaler_scale (float): Time scaling factor.
        scalers (dict): Scaling factors for n, e, i.
        physics_targets (dict): Theoretical derivatives {dn_dt_phys, de_dt_phys, di_dt_phys}.
        
    Returns:
        torch.Tensor: Combined Log-MSE of the physics residuals.
    """
    # x: [batch, seq_len, 1]
    y_pred = model(x) # [batch, seq_len, 3] -> n, e, i
    
    n_pred = y_pred[:, :, 0:1]
    e_pred = y_pred[:, :, 1:2]
    i_pred = y_pred[:, :, 2:3]
    
    def get_grad(output, inputs):
        return torch.autograd.grad(
            outputs=output, 
            inputs=inputs, 
            grad_outputs=torch.ones_like(output),
            create_graph=True,
            retain_graph=True,
            only_inputs=True
        )[0]

    # Derivatives with respect to time (x)
    dn_dt_norm = get_grad(n_pred, x)
    de_dt_norm = get_grad(e_pred, x)
    di_dt_norm = get_grad(i_pred, x)
    
    # Convert to physical units: dY/dt = dY_norm/dt_norm * (Y_range / t_range)
    dn_dt_pred_phys = dn_dt_norm * (t_scaler_scale / scalers['n'])
    de_dt_pred_phys = de_dt_norm * (t_scaler_scale / scalers['e'])
    di_dt_pred_phys = di_dt_norm * (t_scaler_scale / scalers['i'])
    
    # Last time step
    dn_dt_last = dn_dt_pred_phys[:, -1, :]
    de_dt_last = de_dt_pred_phys[:, -1, :]
    di_dt_last = di_dt_pred_phys[:, -1, :]
    
    # Combined loss with weighting:
    # 1. Inclination (di/dt ≈ 0) is the MOST CRITICAL for maneuvers.
    # We use a higher weight to ensure any jump in i is seen as a physical violation.
    loss_i = F.mse_loss(di_dt_last, physics_targets['i'].view(-1, 1))
    
    # 2. Mean Motion (dn/dt): Atmospheric drag.
    loss_n = F.mse_loss(dn_dt_last, physics_targets['n'].view(-1, 1))
    
    # 3. Eccentricity: Circularization trend.
    loss_e = F.mse_loss(de_dt_last, physics_targets['e'].view(-1, 1))
    
    # Weighting: Inclination (10x more weight than others)
    # This makes the PINN an inclination-sensitive "alarm"
    total_mse = 0.5 * loss_n + 0.1 * loss_e + 5.0 * loss_i
    
    return torch.log(1 + total_mse)

if __name__ == "__main__":
    # Test model
    model = PINN_LSTM()
    test_input = torch.randn(8, 15, 1, requires_grad=True)
    output = model(test_input)
    print(f"Output shape: {output.shape}") # Expected [8, 1]
    
    # Test params count
    params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {params}") # Expected < 10,000
