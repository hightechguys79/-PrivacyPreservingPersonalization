"""
Business feature engineering for privacy-preserving personalization.
Converts business data into ML features for training.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import Dataset
from datetime import datetime
from typing import Tuple, List, Dict, Any
import os
import warnings
from pathlib import Path

class BusinessDataset(Dataset):
    """PyTorch Dataset for business recommendation data."""
    
    def __init__(self, features: np.ndarray, targets: np.ndarray):
        self.features = torch.FloatTensor(features)
        self.targets = torch.FloatTensor(targets)
        
    def __repr__(self) -> str:
        return f"BusinessDataset(samples={len(self)}, features={self.features.shape[1]})"
    
    def __len__(self):
        return len(self.features)
    
    def __getitem__(self, idx):
        return self.features[idx], self.targets[idx]

def create_customer_features(customers_df: pd.DataFrame) -> pd.DataFrame:
    """Create customer feature encodings.
    
    Args:
        customers_df: DataFrame containing customer information
        
    Returns:
        DataFrame with encoded customer features
    """
    customer_features = customers_df.copy()
    
    # Encode categorical variables (keeping for potential future use)
    categorical_columns = ['age_group', 'gender', 'loyalty_tier', 'family_status', 'psychographic_category']
    label_encoders = {}
    
    for col in categorical_columns:
        if col in customer_features.columns:
            le = LabelEncoder()
            customer_features[f'{col}_encoded'] = le.fit_transform(customer_features[col])
            label_encoders[col] = le
    
    # Create one-hot encodings for better representation
    age_dummies = pd.get_dummies(customer_features['age_group'], prefix='age')
    gender_dummies = pd.get_dummies(customer_features['gender'], prefix='gender')
    loyalty_dummies = pd.get_dummies(customer_features['loyalty_tier'], prefix='loyalty')
    family_dummies = pd.get_dummies(customer_features['family_status'], prefix='family')
    psycho_dummies = pd.get_dummies(customer_features['psychographic_category'], prefix='psycho')
    
    # Combine all features
    customer_features = pd.concat([
        customer_features[['customer_id']],
        age_dummies,
        gender_dummies, 
        loyalty_dummies,
        family_dummies,
        psycho_dummies
    ], axis=1)
    
    return customer_features

def create_product_features(products_df: pd.DataFrame) -> pd.DataFrame:
    """Create product feature encodings.
    
    Args:
        products_df: DataFrame containing product information
        
    Returns:
        DataFrame with encoded product features
    """
    product_features = products_df.copy()
    
    # Normalize price (min-max scaling)
    price_min, price_max = product_features['price'].min(), product_features['price'].max()
    price_range = price_max - price_min
    
    if price_range > 0:
        product_features['price_normalized'] = (product_features['price'] - price_min) / price_range
    else:
        product_features['price_normalized'] = 0.0  # Handle edge case where all prices are the same
    
    # Create price bins with error handling
    try:
        product_features['price_bin'] = pd.cut(
            product_features['price'], 
            bins=5, 
            labels=['very_low', 'low', 'medium', 'high', 'very_high']
        )
    except ValueError:
        # Handle case with insufficient unique values
        product_features['price_bin'] = 'medium'
    
    # One-hot encode categorical features
    category_dummies = pd.get_dummies(product_features['category'], prefix='cat')
    subcategory_dummies = pd.get_dummies(product_features['sub_category'], prefix='subcat')
    brand_dummies = pd.get_dummies(product_features['brand'], prefix='brand')
    price_bin_dummies = pd.get_dummies(product_features['price_bin'], prefix='price_bin')
    
    # Combine features
    product_features = pd.concat([
        product_features[['product_id', 'price_normalized']],
        category_dummies,
        subcategory_dummies,
        brand_dummies,
        price_bin_dummies
    ], axis=1)
    
    return product_features

def create_interaction_features(interactions_df: pd.DataFrame, transactions_df: pd.DataFrame) -> pd.DataFrame:
    """Create interaction and purchase history features.
    
    Args:
        interactions_df: DataFrame containing user-product interactions
        transactions_df: DataFrame containing purchase transactions
        
    Returns:
        DataFrame with combined interaction and purchase features
    """
    
    # Aggregate interaction features per customer-product pair
    interaction_agg = interactions_df.groupby(['customer_id', 'product_id']).agg({
        'viewed': 'sum',
        'clicked': 'sum', 
        'added_to_cart': 'sum',
        'frequency': 'sum'
    }).reset_index()
    
    # Create purchase history from transactions
    # Flatten transaction data to get customer-product purchases
    transaction_items = []
    
    for _, row in transactions_df.iterrows():
        try:
            products = row['product_id'] if isinstance(row['product_id'], list) else [row['product_id']]
            quantities = row['quantity'] if isinstance(row['quantity'], list) else [row['quantity']]
            
            # Ensure equal length lists
            if len(products) != len(quantities):
                quantities = [quantities[0]] * len(products) if quantities else [1] * len(products)
            
            for product_id, quantity in zip(products, quantities):
                transaction_items.append({
                    'customer_id': row['customer_id'],
                    'product_id': product_id,
                    'quantity': max(1, int(quantity)) if pd.notna(quantity) else 1,
                    'total_amount': float(row['total_amount']) if pd.notna(row['total_amount']) else 0.0,
                    'timestamp': row['timestamp']
                })
        except (KeyError, ValueError, TypeError) as e:
            warnings.warn(f"Skipping transaction row due to error: {e}")
            continue
    
    purchase_df = pd.DataFrame(transaction_items)
    
    # Aggregate purchase features
    if not purchase_df.empty:
        purchase_agg = purchase_df.groupby(['customer_id', 'product_id']).agg({
            'quantity': 'sum',
            'total_amount': 'sum'
        }).reset_index()
        purchase_agg['purchased'] = 1  # Binary indicator of purchase
    else:
        purchase_agg = pd.DataFrame(columns=['customer_id', 'product_id', 'quantity', 'total_amount', 'purchased'])
    
    # Merge interaction and purchase data
    if not purchase_agg.empty:
        combined_features = pd.merge(interaction_agg, purchase_agg, 
                                   on=['customer_id', 'product_id'], how='outer')
    else:
        combined_features = interaction_agg.copy()
        combined_features['quantity'] = 0
        combined_features['total_amount'] = 0.0
        combined_features['purchased'] = 0
    
    # Fill missing values
    combined_features = combined_features.fillna(0)
    
    return combined_features

def create_training_dataset(customers_df: pd.DataFrame, products_df: pd.DataFrame, 
                          transactions_df: pd.DataFrame, interactions_df: pd.DataFrame,
                          test_size: float = 0.2, random_seed: int = 42) -> Tuple[BusinessDataset, BusinessDataset, Dict[str, Any]]:
    """Create training and validation datasets from business data.
    
    Args:
        customers_df: Customer information DataFrame
        products_df: Product information DataFrame
        transactions_df: Transaction history DataFrame
        interactions_df: User-product interaction DataFrame
        test_size: Proportion of data for validation (default: 0.2)
        random_seed: Random seed for reproducibility (default: 42)
        
    Returns:
        Tuple of (train_dataset, val_dataset, feature_info)
    """
    
    print("🔧 Engineering features from business data...")
    
    # Create feature encodings
    customer_features = create_customer_features(customers_df)
    product_features = create_product_features(products_df)
    interaction_features = create_interaction_features(interactions_df, transactions_df)
    
    
    # Create customer-product pairs for training
    training_samples = []
    
    # Sample strategy: create positive and negative examples
    # Positive examples: customers who purchased/interacted with products
    positive_samples = interaction_features[interaction_features['purchased'] == 1].copy()
    positive_samples['target'] = 1
    
    # Negative examples: random customer-product pairs without purchases
    # Sample customers and products that don't have interactions
    all_customers = set(customers_df['customer_id'])
    all_products = set(products_df['product_id'])
    existing_pairs = set(zip(interaction_features['customer_id'], interaction_features['product_id']))
    
    # Create negative samples with improved sampling
    negative_samples = []
    num_negative = min(len(positive_samples) * 2, 10000)  # 2:1 ratio, capped at 10k
    
    # Set random seed for reproducibility
    np.random.seed(random_seed)
    
    # Convert to lists for faster sampling
    customer_list = list(all_customers)
    product_list = list(all_products)
    
    attempts = 0
    max_attempts = num_negative * 10
    
    while len(negative_samples) < num_negative and attempts < max_attempts:
        customer_id = np.random.choice(customer_list)
        product_id = np.random.choice(product_list)
        
        if (customer_id, product_id) not in existing_pairs:
            negative_samples.append({
                'customer_id': customer_id,
                'product_id': product_id,
                'viewed': 0,
                'clicked': 0,
                'added_to_cart': 0,
                'frequency': 0,
                'quantity': 0,
                'total_amount': 0.0,
                'purchased': 0,
                'target': 0
            })
            existing_pairs.add((customer_id, product_id))
        
        attempts += 1
    
    negative_df = pd.DataFrame(negative_samples)
    
    # Combine positive and negative samples
    all_samples = pd.concat([positive_samples, negative_df], ignore_index=True)
    
    print(f"✅ Created {len(positive_samples):,} positive and {len(negative_samples):,} negative samples")
    
    # Merge with customer and product features
    training_data = all_samples.merge(customer_features, on='customer_id', how='left')
    training_data = training_data.merge(product_features, on='product_id', how='left')
    
    # Remove ID columns and target for features
    feature_columns = [col for col in training_data.columns 
                      if col not in ['customer_id', 'product_id', 'target']]
    
    X = training_data[feature_columns].values
    y = training_data['target'].values
    
    # Handle any remaining NaN values and ensure numeric types
    X = np.nan_to_num(X, nan=0.0)
    
    # Convert to float64 to ensure compatibility
    X = X.astype(np.float64)
    
    print(f"🎯 Final feature matrix shape: {X.shape}")
    print(f"📈 Target distribution: {np.bincount(y.astype(int))}")
    
    # Split into train/validation with stratification
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, 
        test_size=test_size, 
        random_state=random_seed, 
        stratify=y
    )
    
    # Create PyTorch datasets
    train_dataset = BusinessDataset(X_train, y_train)
    val_dataset = BusinessDataset(X_val, y_val)
    
    # Save feature info for later use
    feature_info = {
        'feature_columns': feature_columns,
        'input_dim': X.shape[1],
        'num_samples': len(X),
        'positive_ratio': np.mean(y)
    }
    
    # Save to file for reference using pathlib
    output_dir = Path('datasets/business')
    output_dir.mkdir(parents=True, exist_ok=True)
    
    feature_df = pd.DataFrame({'feature_name': feature_columns})
    feature_df.to_csv(output_dir / 'feature_names.csv', index=False)
    
    print(f"💾 Saved feature information: {len(feature_columns)} features")
    
    return train_dataset, val_dataset, feature_info

def load_business_datasets(data_dir: str = 'datasets/business') -> Tuple[BusinessDataset, BusinessDataset, Dict[str, Any]]:
    """Load business datasets for training.
    
    Args:
        data_dir: Directory containing the business data files
        
    Returns:
        Tuple of (train_dataset, val_dataset, feature_info)
    """
    
    # Load business data with error handling
    data_path = Path(data_dir)
    
    try:
        customers_df = pd.read_csv(data_path / 'customers.csv')
        products_df = pd.read_csv(data_path / 'products.csv')
        transactions_df = pd.read_csv(data_path / 'transactions.csv')
        interactions_df = pd.read_csv(data_path / 'interactions.csv')
        
        print(f"📁 Loaded data from {data_path}")
        print(f"   - Customers: {len(customers_df):,}")
        print(f"   - Products: {len(products_df):,}")
        print(f"   - Transactions: {len(transactions_df):,}")
        print(f"   - Interactions: {len(interactions_df):,}")
        
    except FileNotFoundError as e:
        raise FileNotFoundError(f"Required data file not found: {e}")
    except Exception as e:
        raise RuntimeError(f"Error loading business data: {e}")
    
    # Create training datasets
    train_dataset, val_dataset, feature_info = create_training_dataset(
        customers_df, products_df, transactions_df, interactions_df
    )
    
    return train_dataset, val_dataset, feature_info

if __name__ == "__main__":
    # Test the feature engineering
    train_ds, val_ds, info = load_business_datasets()
    print(f"\n🎉 Business datasets ready!")
    print(f"📊 Training samples: {len(train_ds):,}")
    print(f"🔍 Validation samples: {len(val_ds):,}")
    print(f"🎯 Input dimensions: {info['input_dim']}")
    print(f"📈 Positive ratio: {info['positive_ratio']:.3f}")
