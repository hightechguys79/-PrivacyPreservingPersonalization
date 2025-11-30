"""
Enhanced data generator with personal information, ethnicity, and fairness considerations.
Adds the "good to have" features while maintaining simplicity.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random
from typing import List, Dict
import uuid
import hashlib

class EnhancedDataGenerator:
    """Enhanced data generator with personal info and fairness features."""
    
    def __init__(self, seed: int = 42):
        self.rng = np.random.RandomState(seed)
        random.seed(seed)
        
        # Enhanced customer attributes
        self.age_groups = ["18-25", "26-35", "36-45", "46-55", "56-65", "65+"]
        self.genders = ["Male", "Female", "Non-binary"]
        self.ethnicities = ["White", "Black", "Hispanic", "Asian", "Native American", "Mixed", "Other"]
        self.loyalty_tiers = ["Bronze", "Silver", "Gold", "Platinum"]
        self.family_statuses = ["Single", "Couple", "Family_Small", "Family_Large"]
        self.psychographic_categories = ["Price_Conscious", "Quality_Seeker", "Convenience_Focused", "Brand_Loyal", "Trendsetter"]
        
        # Product categories for realistic CTR variation
        self.categories = {
            "Electronics": ["Smartphones", "Laptops", "Tablets", "Audio", "Accessories"],
            "Clothing": ["Men_Apparel", "Women_Apparel", "Kids_Apparel", "Shoes", "Accessories"],
            "Home": ["Furniture", "Kitchen", "Decor", "Bedding", "Storage"],
            "Beauty": ["Skincare", "Makeup", "Haircare", "Fragrance", "Tools"],
            "Sports": ["Fitness", "Outdoor", "Team_Sports", "Athletic_Wear", "Equipment"],
            "Books": ["Fiction", "Non_Fiction", "Educational", "Children", "Digital"],
            "Grocery": ["Fresh", "Packaged", "Beverages", "Snacks", "Health"]
        }
        
        self.brands = {
            "Electronics": ["TechCorp", "InnovateTech", "DigitalPro", "SmartDevices", "FutureTech"],
            "Clothing": ["StyleBrand", "FashionForward", "ComfortWear", "TrendyThreads", "ClassicStyle"],
            "Home": ["HomeComfort", "ModernLiving", "CozySpaces", "DesignHub", "FunctionalHome"],
            "Beauty": ["GlowBeauty", "NaturalGlow", "LuxuryBeauty", "EverydayBeauty", "PremiumCare"],
            "Sports": ["ActiveLife", "SportsPro", "FitnessFirst", "OutdoorAdventure", "TeamSpirit"],
            "Books": ["ReadMore", "KnowledgeHub", "StoryTime", "LearnFast", "BookWorld"],
            "Grocery": ["FreshChoice", "HealthyEats", "QualityFood", "NaturalSelect", "EverydayEssentials"]
        }
        
        # First and last names for realistic personal info
        self.first_names = {
            "Male": ["James", "John", "Robert", "Michael", "William", "David", "Richard", "Joseph", "Thomas", "Christopher"],
            "Female": ["Mary", "Patricia", "Jennifer", "Linda", "Elizabeth", "Barbara", "Susan", "Jessica", "Sarah", "Karen"],
            "Non-binary": ["Alex", "Jordan", "Taylor", "Casey", "Riley", "Avery", "Quinn", "Sage", "River", "Phoenix"]
        }
        
        self.last_names = ["Smith", "Johnson", "Williams", "Brown", "Jones", "Garcia", "Miller", "Davis", "Rodriguez", "Martinez",
                          "Hernandez", "Lopez", "Gonzalez", "Wilson", "Anderson", "Thomas", "Taylor", "Moore", "Jackson", "Martin"]
    
    def generate_personal_info(self, gender: str) -> Dict:
        """Generate realistic personal information."""
        first_name = self.rng.choice(self.first_names[gender])
        last_name = self.rng.choice(self.last_names)
        
        # Generate email based on name
        email_domains = ["gmail.com", "yahoo.com", "hotmail.com", "outlook.com", "company.com"]
        email = f"{first_name.lower()}.{last_name.lower()}@{self.rng.choice(email_domains)}"
        
        return {
            "name": f"{first_name} {last_name}",
            "email": email,
            "first_name": first_name,
            "last_name": last_name
        }
    
    def encrypt_personal_info(self, info: Dict) -> Dict:
        """Encrypt personal information for privacy demonstration."""
        encrypted = {}
        for key, value in info.items():
            # Use SHA-256 hash as encryption simulation
            encrypted[f"{key}_encrypted"] = hashlib.sha256(str(value).encode()).hexdigest()[:16]
        return encrypted
    
    def generate_enhanced_customers(self, num_customers: int = 5000) -> pd.DataFrame:
        """Generate enhanced customer data with personal info and ethnicity."""
        customers = []
        
        for i in range(num_customers):
            customer_id = f"CUST_{i+1:05d}"
            
            # Basic demographics with realistic distributions
            age_group = self.rng.choice(self.age_groups, p=[0.15, 0.25, 0.25, 0.20, 0.10, 0.05])
            gender = self.rng.choice(self.genders, p=[0.48, 0.48, 0.04])
            ethnicity = self.rng.choice(self.ethnicities, p=[0.60, 0.13, 0.18, 0.06, 0.01, 0.015, 0.005])
            
            # Business attributes
            loyalty_tier = self.rng.choice(self.loyalty_tiers, p=[0.40, 0.35, 0.20, 0.05])
            family_status = self.rng.choice(self.family_statuses, p=[0.30, 0.25, 0.30, 0.15])
            psychographic = self.rng.choice(self.psychographic_categories)
            
            # Personal information
            personal_info = self.generate_personal_info(gender)
            encrypted_info = self.encrypt_personal_info(personal_info)
            
            customer = {
                'customer_id': customer_id,
                'age_group': age_group,
                'gender': gender,
                'ethnicity': ethnicity,
                'loyalty_tier': loyalty_tier,
                'family_status': family_status,
                'psychographic_category': psychographic,
                **personal_info,
                **encrypted_info
            }
            
            customers.append(customer)
        
        return pd.DataFrame(customers)
    
    def generate_products_with_categories(self, num_products: int = 2000) -> pd.DataFrame:
        """Generate products with realistic category distributions."""
        products = []
        
        for i in range(num_products):
            product_id = f"PROD_{i+1:05d}"
            
            # Select category and subcategory
            category = self.rng.choice(list(self.categories.keys()))
            sub_category = self.rng.choice(self.categories[category])
            brand = self.rng.choice(self.brands[category])
            
            # Price based on category
            price_ranges = {
                "Electronics": (50, 2000),
                "Clothing": (15, 300),
                "Home": (25, 800),
                "Beauty": (10, 150),
                "Sports": (20, 500),
                "Books": (5, 50),
                "Grocery": (1, 25)
            }
            
            min_price, max_price = price_ranges[category]
            price = round(self.rng.uniform(min_price, max_price), 2)
            
            products.append({
                'product_id': product_id,
                'category': category,
                'sub_category': sub_category,
                'brand': brand,
                'price': price
            })
        
        return pd.DataFrame(products)
    
    def generate_biased_interactions(self, customers_df: pd.DataFrame, products_df: pd.DataFrame, 
                                   num_interactions: int = 50000) -> pd.DataFrame:
        """Generate interactions with potential bias to test fairness."""
        interactions = []
        
        # Create bias patterns (to be detected and corrected)
        bias_patterns = {
            # Age bias: younger users get more electronics recommendations
            'age_electronics': {'18-25': 1.5, '26-35': 1.3, '36-45': 1.0, '46-55': 0.8, '56-65': 0.6, '65+': 0.4},
            # Gender bias: different categories preferred
            'gender_beauty': {'Male': 0.3, 'Female': 1.8, 'Non-binary': 1.0},
            # Ethnicity bias: ensure no systematic bias
            'ethnicity_neutral': {eth: 1.0 for eth in self.ethnicities}
        }
        
        electronics_products = products_df[products_df['category'] == 'Electronics']['product_id'].tolist()
        beauty_products = products_df[products_df['category'] == 'Beauty']['product_id'].tolist()
        
        for i in range(num_interactions):
            interaction_id = f"INT_{i+1:06d}"
            
            # Select random customer and product
            customer = customers_df.sample(1).iloc[0]
            product = products_df.sample(1).iloc[0]
            
            # Apply bias patterns for demonstration
            bias_multiplier = 1.0
            
            if product['category'] == 'Electronics':
                bias_multiplier *= bias_patterns['age_electronics'].get(customer['age_group'], 1.0)
            
            if product['category'] == 'Beauty':
                bias_multiplier *= bias_patterns['gender_beauty'].get(customer['gender'], 1.0)
            
            # Generate interaction probabilities with bias
            view_prob = min(0.8 * bias_multiplier, 0.95)
            click_prob = min(0.3 * bias_multiplier, 0.6)
            cart_prob = min(0.1 * bias_multiplier, 0.3)
            
            viewed = self.rng.random() < view_prob
            clicked = viewed and (self.rng.random() < click_prob)
            added_to_cart = clicked and (self.rng.random() < cart_prob)
            
            frequency = self.rng.randint(1, 5) if viewed else 1
            
            interactions.append({
                'interaction_id': interaction_id,
                'customer_id': customer['customer_id'],
                'product_id': product['product_id'],
                'timestamp': datetime.now() - timedelta(days=self.rng.randint(0, 365)),
                'viewed': viewed,
                'clicked': clicked,
                'added_to_cart': added_to_cart,
                'frequency': frequency
            })
        
        return pd.DataFrame(interactions)
    
    def analyze_fairness_metrics(self, customers_df: pd.DataFrame, interactions_df: pd.DataFrame) -> Dict:
        """Analyze fairness across demographic groups."""
        # Merge customer data with interactions
        merged_df = interactions_df.merge(customers_df[['customer_id', 'gender', 'ethnicity', 'age_group']], 
                                        on='customer_id', how='left')
        
        fairness_metrics = {}
        
        # Analyze by demographic groups
        for demographic in ['gender', 'ethnicity', 'age_group']:
            group_stats = {}
            
            for group in merged_df[demographic].unique():
                if pd.isna(group):
                    continue
                
                group_data = merged_df[merged_df[demographic] == group]
                
                if len(group_data) > 0:
                    group_stats[group] = {
                        'total_interactions': len(group_data),
                        'click_rate': group_data['clicked'].mean(),
                        'cart_rate': group_data['added_to_cart'].mean(),
                        'avg_frequency': group_data['frequency'].mean()
                    }
            
            fairness_metrics[demographic] = group_stats
        
        return fairness_metrics

def generate_enhanced_datasets():
    """Generate all enhanced datasets with personal info and fairness features."""
    print("🚀 Generating Enhanced Business Datasets...")
    
    generator = EnhancedDataGenerator(seed=42)
    
    # Generate enhanced data
    print("👥 Generating enhanced customers with personal info...")
    customers_df = generator.generate_enhanced_customers(5000)
    
    print("🛍️ Generating products with categories...")
    products_df = generator.generate_products_with_categories(2000)
    
    print("🔄 Generating interactions with bias patterns...")
    interactions_df = generator.generate_biased_interactions(customers_df, products_df, 50000)
    
    # Generate seasonal data (simplified)
    print("📅 Generating seasonal contexts...")
    dates = pd.date_range(start='2023-01-01', end='2023-12-31', freq='D')
    seasonal_df = pd.DataFrame({
        'date': dates,
        'season': ['Winter' if month in [12,1,2] else 'Spring' if month in [3,4,5] 
                  else 'Summer' if month in [6,7,8] else 'Fall' for month in dates.month],
        'day_of_week': dates.day_name(),
        'special_event': ['None'] * len(dates)  # Simplified for now
    })
    
    # Generate transaction data (simplified)
    print("💳 Generating transactions...")
    transaction_customers = customers_df.sample(n=min(2000, len(customers_df)))
    transactions = []
    
    for _, customer in transaction_customers.iterrows():
        num_transactions = generator.rng.randint(1, 10)
        for t in range(num_transactions):
            transaction_id = f"TXN_{len(transactions)+1:06d}"
            
            # Select random products for transaction
            num_products = generator.rng.randint(1, 5)
            selected_products = products_df.sample(n=num_products)
            
            total_amount = selected_products['price'].sum()
            
            transactions.append({
                'transaction_id': transaction_id,
                'customer_id': customer['customer_id'],
                'timestamp': datetime.now() - timedelta(days=generator.rng.randint(0, 365)),
                'product_id': selected_products.iloc[0]['product_id'],  # Simplified: one product per row
                'quantity': generator.rng.randint(1, 3),
                'total_amount': total_amount,
                'payment_type': generator.rng.choice(['Credit', 'Debit', 'Cash', 'Digital_Wallet']),
                'discount_applied': generator.rng.uniform(0, 0.2),
                'basket_size': len(selected_products)
            })
    
    transactions_df = pd.DataFrame(transactions)
    
    # Analyze fairness
    print("⚖️ Analyzing fairness metrics...")
    fairness_metrics = generator.analyze_fairness_metrics(customers_df, interactions_df)
    
    # Save datasets
    print("💾 Saving enhanced datasets...")
    import os
    os.makedirs('datasets/enhanced', exist_ok=True)
    
    customers_df.to_csv('datasets/enhanced/customers.csv', index=False)
    products_df.to_csv('datasets/enhanced/products.csv', index=False)
    transactions_df.to_csv('datasets/enhanced/transactions.csv', index=False)
    interactions_df.to_csv('datasets/enhanced/interactions.csv', index=False)
    seasonal_df.to_csv('datasets/enhanced/seasonal.csv', index=False)
    
    # Save fairness analysis
    import json
    with open('datasets/enhanced/fairness_analysis.json', 'w') as f:
        json.dump(fairness_metrics, f, indent=2, default=str)
    
    print("✅ Enhanced datasets generated successfully!")
    print(f"👥 Customers: {len(customers_df):,} (with personal info & ethnicity)")
    print(f"🛍️ Products: {len(products_df):,}")
    print(f"💳 Transactions: {len(transactions_df):,}")
    print(f"🔄 Interactions: {len(interactions_df):,}")
    print(f"📅 Seasonal Records: {len(seasonal_df):,}")
    print(f"⚖️ Fairness analysis saved")
    
    # Display sample fairness metrics
    print("\n📊 Sample Fairness Metrics:")
    for demographic, stats in fairness_metrics.items():
        print(f"\n{demographic.title()} Distribution:")
        for group, metrics in stats.items():
            print(f"  {group}: Click Rate = {metrics['click_rate']:.3f}, Cart Rate = {metrics['cart_rate']:.3f}")
    
    return customers_df, products_df, transactions_df, interactions_df, seasonal_df, fairness_metrics

if __name__ == "__main__":
    generate_enhanced_datasets()
