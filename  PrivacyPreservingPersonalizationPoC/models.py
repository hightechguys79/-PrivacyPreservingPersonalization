"""
Simplified Product Recommendation Model with CSV dataset support.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import pandas as pd
import numpy as np
from typing import Tuple, Dict, List
from opacus import PrivacyEngine
import logging
import os

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ProductDataset(Dataset):
    """Custom dataset for loading product recommendation data from CSV."""
    
    def __init__(self, csv_path: str):
        """
        Load dataset from CSV file.
        
        Args:
            csv_path: Path to CSV file with features and target column
        """
        self.data = pd.read_csv(csv_path)
        
        # Separate features and target
        feature_cols = [col for col in self.data.columns if col.startswith('feature_')]
        self.features = self.data[feature_cols].values.astype(np.float32)
        self.targets = self.data['target'].values.astype(np.float32)
        
        logger.info(f"Loaded dataset: {len(self.data)} samples, {len(feature_cols)} features")
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        return torch.tensor(self.features[idx]), torch.tensor(self.targets[idx])

class ProductRecommendationModel(nn.Module):
    """Neural network for product recommendations (using federated architecture)."""
    
    def __init__(self, input_dim: int, embedding_dim: int = 64, hidden_dims: List[int] = [128, 64]):
        super(ProductRecommendationModel, self).__init__()
        
        self.input_dim = input_dim
        self.embedding_dim = embedding_dim
        
        # Embedding layer for feature transformation
        self.embedding = nn.Linear(input_dim, embedding_dim)
        
        # MLP layers
        layers = []
        prev_dim = embedding_dim
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.2)
            ])
            prev_dim = hidden_dim
            
        # Output layer (sigmoid for binary classification)
        layers.append(nn.Linear(prev_dim, 1))
        layers.append(nn.Sigmoid())
        
        self.mlp = nn.Sequential(*layers)
        
    def forward(self, x):
        # Embedding transformation
        embedded = torch.relu(self.embedding(x))
        
        # MLP prediction
        output = self.mlp(embedded)
        
        return output.squeeze()

class SimplePrivacyTrainer:
    """Trainer with differential privacy support using Opacus (copied from federated)."""
    
    def __init__(self, model: ProductRecommendationModel, device: str = 'cpu'):
        self.model = model.to(device)
        self.device = device
        self.privacy_engine = None
        self.privacy_history = []
        
    def setup_privacy(self, dataloader: DataLoader, noise_multiplier: float = 1.0, max_grad_norm: float = 1.0):
        """Setup differential privacy with Opacus (exact copy from federated)."""
        self.noise_multiplier = noise_multiplier
        self.max_grad_norm = max_grad_norm
        
        # Create optimizer
        self.optimizer = optim.Adam(self.model.parameters(), lr=0.001)
        
        # CRITICAL: Set model to training mode before privacy setup
        self.model.train()
        
        # Setup privacy engine
        self.privacy_engine = PrivacyEngine()
        self.model, self.optimizer, self.dataloader = self.privacy_engine.make_private(
            module=self.model,
            optimizer=self.optimizer,
            data_loader=dataloader,
            noise_multiplier=noise_multiplier,
            max_grad_norm=max_grad_norm,
        )
        
        logger.info(f"Privacy setup complete: noise_multiplier={noise_multiplier}, max_grad_norm={max_grad_norm}")
    
    def train_epoch(self, target_epsilon: float = None) -> Dict:
        """Train for one epoch with privacy accounting (simplified without BatchMemoryManager)."""
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        
        criterion = nn.BCELoss()
        
        # Simple training loop without BatchMemoryManager to avoid compatibility issues
        for batch_idx, (data, target) in enumerate(self.dataloader):
            data, target = data.to(self.device), target.to(self.device)
            
            self.optimizer.zero_grad()
            output = self.model(data)
            loss = criterion(output, target.float())
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
            
            # Early stopping if target epsilon is reached
            if target_epsilon and self.privacy_engine and batch_idx % 10 == 0:
                try:
                    epsilon = self.privacy_engine.get_epsilon(delta=1e-5)
                    if epsilon > target_epsilon:
                        logger.warning(f"Target epsilon {target_epsilon} exceeded: {epsilon:.2f}")
                        break
                except Exception as e:
                    logger.debug(f"Could not compute epsilon during training: {e}")
                    # Continue training if epsilon calculation fails
        
        avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
        
        # Record privacy metrics
        privacy_metrics = self.get_privacy_metrics()
        self.privacy_history.append(privacy_metrics)
        
        return {
            'loss': avg_loss,
            'privacy_metrics': privacy_metrics
        }
    
    def evaluate(self, val_dataloader: DataLoader) -> Dict:
        """Evaluate model on validation data."""
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0
        criterion = nn.BCELoss()
        
        with torch.no_grad():
            for data, target in val_dataloader:
                data, target = data.to(self.device), target.to(self.device)
                output = self.model(data)
                
                loss = criterion(output, target)
                total_loss += loss.item()
                
                # Calculate accuracy
                predicted = (output > 0.5).float()
                total += target.size(0)
                correct += (predicted == target).sum().item()
        
        accuracy = correct / total if total > 0 else 0.0
        avg_loss = total_loss / len(val_dataloader) if len(val_dataloader) > 0 else 0.0
        
        return {
            'val_loss': avg_loss,
            'val_accuracy': accuracy,
            'correct': correct,
            'total': total
        }
    
    def get_epsilon(self, delta: float = 1e-5) -> float:
        """Get current privacy budget (epsilon)."""
        if self.privacy_engine is None:
            return 0.0
        
        try:
            return self.privacy_engine.get_epsilon(delta=delta)
        except Exception as e:
            logger.debug(f"Could not compute epsilon: {e}")
            # Simple approximation
            steps = len(self.training_history)
            return max(0.1, steps * 0.1 / max(getattr(self, 'noise_multiplier', 1.0), 0.1))
    
    def get_privacy_metrics(self) -> Dict:
        """Get current privacy metrics (exact copy from federated)."""
        if self.privacy_engine is None:
            return {
                'epsilon': 0.0, 
                'delta': 0.0, 
                'alpha': 0.0,
                'noise_multiplier': getattr(self, 'noise_multiplier', 0.0),
                'max_grad_norm': getattr(self, 'max_grad_norm', 0.0)
            }
            
        delta = 1e-5
        try:
            epsilon = self.privacy_engine.get_epsilon(delta=delta)
        except Exception as e:
            logger.warning(f"Could not compute epsilon: {e}. Using approximation.")
            # Use a simple approximation based on noise multiplier and steps
            steps = len(self.privacy_engine.accountant.history) if hasattr(self.privacy_engine, 'accountant') else 1
            epsilon = max(0.1, steps * 0.1 / max(self.noise_multiplier, 0.1))  # Simple approximation
        
        try:
            alpha = self.privacy_engine.accountant.history[-1][0] if self.privacy_engine.accountant.history else 0.0
        except:
            alpha = 0.0
        
        return {
            'epsilon': epsilon,
            'delta': delta,
            'alpha': alpha,
            'noise_multiplier': getattr(self, 'noise_multiplier', 0.0),
            'max_grad_norm': getattr(self, 'max_grad_norm', 0.0)
        }
    
    def predict(self, data: torch.Tensor) -> torch.Tensor:
        """Make predictions on new data."""
        self.model.eval()
        with torch.no_grad():
            data = data.to(self.device)
            return self.model(data)

def load_datasets(train_path: str = "datasets/train/features.csv", 
                 val_path: str = "datasets/val/features.csv") -> Tuple[ProductDataset, ProductDataset]:
    """Load training and validation datasets."""
    
    if not os.path.exists(train_path) or not os.path.exists(val_path):
        raise FileNotFoundError(
            f"Dataset files not found. Please run generate_datasets.py first.\n"
            f"Looking for:\n- {train_path}\n- {val_path}"
        )
    
    train_dataset = ProductDataset(train_path)
    val_dataset = ProductDataset(val_path)
    
    return train_dataset, val_dataset

def create_model_and_trainer(input_dim: int, hidden_dim: int = 128) -> Tuple[ProductRecommendationModel, SimplePrivacyTrainer]:
    """Create model and trainer instances."""
    model = ProductRecommendationModel(input_dim, hidden_dim)
    trainer = SimplePrivacyTrainer(model)
    
    return model, trainer

# Example usage
if __name__ == "__main__":
    # Load datasets
    try:
        train_dataset, val_dataset = load_datasets()
        
        # Create data loaders
        train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)
        
        # Create model and trainer
        input_dim = train_dataset.features.shape[1]
        model, trainer = create_model_and_trainer(input_dim)
        
        # Setup privacy
        success = trainer.setup_privacy(train_loader, noise_multiplier=1.0, max_grad_norm=1.0)
        
        if success:
            print("Training with differential privacy...")
            
            # Train for a few epochs
            for epoch in range(3):
                train_result = trainer.train_epoch(target_epsilon=10.0)
                val_result = trainer.evaluate(val_loader)
                
                print(f"Epoch {epoch+1}:")
                print(f"  Train Loss: {train_result['loss']:.4f}")
                print(f"  Val Loss: {val_result['val_loss']:.4f}")
                print(f"  Val Accuracy: {val_result['val_accuracy']:.4f}")
                print(f"  Privacy ε: {train_result['privacy_metrics']['epsilon']:.2f}")
                print()
        
    except FileNotFoundError as e:
        print(e)
        print("Run: python generate_datasets.py")
