import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pandas as pd
import os
import time
from collections import defaultdict, Counter
import json

# Set device for training
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# Configuration
class Config:
    # Model parameters
    vocab_size = 30000  # Appropriate for Telugu
    embedding_dim = 256
    hidden_dim = 512  # Increased for better capacity
    num_encoder_layers = 3
    num_decoder_layers = 2
    dropout = 0.2
    max_seq_len = 128
    
    # Training parameters
    batch_size = 64
    learning_rate = 0.001
    num_epochs = 20
    grad_clip = 1.0
    warmup_steps = 8000
    
    # Data parameters
    data_dir = "/kaggle/input/telugu-text-corpus"  # Update with your dataset path
    checkpoint_dir = "/kaggle/working/checkpoints"
    model_save_path = "/kaggle/working/telugunet_model.pth"
    
    # Generation parameters
    temperature = 0.8
    top_k = 10

config = Config()

# Ensure directories exist
os.makedirs(config.checkpoint_dir, exist_ok=True)

# -----------------------------------------
# Tokenizer for Telugu
# -----------------------------------------
class TeluguTokenizer:
    def __init__(self, vocab_size=config.vocab_size):
        self.vocab_size = vocab_size
        self.vocab = {}
        self.inverse_vocab = {}
        self.special_tokens = {
            '<PAD>': 0,
            '<UNK>': 1,
            '<BOS>': 2,
            '<EOS>': 3
        }
        
    def build_vocab(self, texts):
        """Build vocabulary from text corpus"""
        # Count character frequencies (Telugu uses a syllabic alphabet)
        char_counter = Counter()
        for text in texts:
            # For Telugu, we treat each character as a token
            char_counter.update(list(text))
        
        # Keep most frequent characters
        most_common = char_counter.most_common(self.vocab_size - len(self.special_tokens))
        
        # Build vocabulary
        self.vocab = self.special_tokens.copy()
        for i, (char, _) in enumerate(most_common, start=len(self.special_tokens)):
            self.vocab[char] = i
            
        # Build inverse vocabulary
        self.inverse_vocab = {v: k for k, v in self.vocab.items()}
        
    def encode(self, text):
        """Convert text to token IDs"""
        tokens = []
        # Add BOS token
        tokens.append(self.vocab['<BOS>'])
        
        # Convert each character to token ID
        for char in text:
            tokens.append(self.vocab.get(char, self.vocab['<UNK>']))
            
        # Add EOS token and truncate if needed
        tokens.append(self.vocab['<EOS>'])
        if len(tokens) > config.max_seq_len:
            tokens = tokens[:config.max_seq_len-1] + [self.vocab['<EOS>']]
            
        return tokens
    
    def decode(self, token_ids):
        """Convert token IDs back to text"""
        tokens = []
        for token_id in token_ids:
            if token_id == self.vocab['<BOS>']:
                continue
            if token_id == self.vocab['<EOS>']:
                break
            tokens.append(self.inverse_vocab.get(token_id, '<UNK>'))
            
        return ''.join(tokens)
    
    def save(self, path):
        """Save tokenizer to file"""
        with open(path, 'w', encoding='utf-8') as f:
            json.dump({
                'vocab': self.vocab,
                'vocab_size': self.vocab_size
            }, f, ensure_ascii=False)
            
    def load(self, path):
        """Load tokenizer from file"""
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            self.vocab = data['vocab']
            self.vocab_size = data['vocab_size']
            self.inverse_vocab = {v: k for k, v in self.vocab.items()}

# -----------------------------------------
# Dataset Class for Telugu Text
# -----------------------------------------
class TeluguDataset(Dataset):
    def __init__(self, texts, tokenizer, max_length=config.max_seq_len):
        self.texts = texts
        self.tokenizer = tokenizer
        self.max_length = max_length
        
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = self.texts[idx]
        tokens = self.tokenizer.encode(text)
        
        # Pad sequences to max_length
        if len(tokens) < self.max_length:
            tokens = tokens + [self.tokenizer.vocab['<PAD>']] * (self.max_length - len(tokens))
        
        # Input is all tokens except the last one
        input_ids = torch.tensor(tokens[:-1], dtype=torch.long)
        
        # Target is all tokens except the first one
        target_ids = torch.tensor(tokens[1:], dtype=torch.long)
        
        return input_ids, target_ids

# -----------------------------------------
# Production TeluguNet Model
# -----------------------------------------
class TeluguEmbeddingLayer(nn.Module):
    def __init__(self, vocab_size, embedding_dim=config.embedding_dim, max_len=config.max_seq_len):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, embedding_dim)
        self.position_embedding = nn.Embedding(max_len, embedding_dim)
        
        # Linguistic features (simplified for production)
        self.linguistic_feature_dim = 8
        self.linguistic_projection = nn.Linear(self.linguistic_feature_dim, embedding_dim)
        
        self.dropout = nn.Dropout(config.dropout)
        self.max_len = max_len

    def get_linguistic_features(self, token_ids):
        """Generate simplified linguistic features"""
        batch_size, seq_len = token_ids.shape
        features = torch.zeros(batch_size, seq_len, self.linguistic_feature_dim, 
                              device=token_ids.device)
        
        # Add some basic features (in real implementation, use a morphological analyzer)
        features[:, :, 0] = (token_ids % 5) / 4.0  # Simple pattern feature 1
        features[:, :, 1] = (token_ids % 3) / 2.0  # Simple pattern feature 2
        features[:, :, 2] = (token_ids % 7) / 6.0  # Simple pattern feature 3
        
        return features

    def forward(self, x):
        batch_size, seq_len = x.size()
        
        # Token embeddings
        token_emb = self.token_embedding(x)
        
        # Position embeddings
        positions = torch.arange(seq_len, device=x.device).unsqueeze(0).expand(batch_size, seq_len)
        pos_emb = self.position_embedding(positions)
        
        # Linguistic features
        ling_features = self.linguistic_projection(self.get_linguistic_features(x))
        
        # Combine all embeddings
        embeddings = token_emb + pos_emb + ling_features
        return self.dropout(embeddings)

class MorphologicalEncoder(nn.Module):
    def __init__(self, hidden_dim=config.hidden_dim, num_layers=config.num_encoder_layers):
        super().__init__()
        self.hidden_dim = hidden_dim
        
        # Transformer encoder for better parallelization
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=8,
            dim_feedforward=hidden_dim * 4,
            dropout=config.dropout,
            batch_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, x):
        # Create a mask to ignore padding tokens
        padding_mask = (x == 0)  # Assuming 0 is padding token ID
        
        # Transformer encoder
        encoded = self.encoder(x, src_key_padding_mask=padding_mask)
        return self.norm(encoded)

class SandhiAwareAttention(nn.Module):
    def __init__(self, hidden_dim=config.hidden_dim):
        super().__init__()
        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=8,
            dropout=config.dropout,
            batch_first=True
        )
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        # Self-attention
        attn_output, _ = self.attention(x, x, x)
        
        # Residual connection + layer norm
        output = self.norm(x + self.dropout(attn_output))
        return output

class RuleIntegratedDecoder(nn.Module):
    def __init__(self, hidden_dim=config.hidden_dim, vocab_size=config.vocab_size):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.vocab_size = vocab_size
        
        # Transformer decoder
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=hidden_dim,
            nhead=8,
            dim_feedforward=hidden_dim * 4,
            dropout=config.dropout,
            batch_first=True
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=config.num_decoder_layers)
        
        # Output projection
        self.output_proj = nn.Linear(hidden_dim, vocab_size)
        
        # Rule application (simplified for production)
        self.rule_weights = nn.Parameter(torch.randn(vocab_size) * 0.01)
        
        self.dropout = nn.Dropout(config.dropout)

    def apply_rules(self, logits):
        """Apply simplified rule-based adjustments"""
        # Add rule-based bias (simplified)
        rule_bias = self.rule_weights.unsqueeze(0).unsqueeze(0)
        return logits + rule_bias

    def forward(self, x, memory):
        # Create a mask for causal decoding
        seq_len = x.size(1)
        causal_mask = torch.triu(torch.ones(seq_len, seq_len, device=x.device), diagonal=1).bool()
        
        # Decoder
        decoded = self.decoder(
            x, memory, 
            tgt_mask=causal_mask,
            memory_key_padding_mask=(memory == 0).all(dim=-1)  # Simplified padding mask
        )
        
        # Project to vocabulary
        logits = self.output_proj(self.dropout(decoded))
        
        # Apply rule-based adjustments
        logits = self.apply_rules(logits)
        
        return logits

class KnowledgeGraphMemory(nn.Module):
    def __init__(self, hidden_dim=config.hidden_dim, kg_size=100):
        super().__init__()
        # Simplified knowledge representation
        self.knowledge_embeddings = nn.Embedding(kg_size, hidden_dim)
        self.attention = nn.MultiheadAttention(
            hidden_dim, num_heads=4, dropout=config.dropout, batch_first=True
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, x):
        batch_size, seq_len, _ = x.shape
        
        # Get knowledge embeddings
        kg_embeddings = self.knowledge_embeddings.weight.unsqueeze(0).expand(batch_size, -1, -1)
        
        # Attend over knowledge
        attended, _ = self.attention(x, kg_embeddings, kg_embeddings)
        
        # Residual connection
        return self.norm(x + attended)

class TeluguNet(nn.Module):
    def __init__(self, vocab_size=config.vocab_size):
        super().__init__()
        self.vocab_size = vocab_size
        
        # Model components
        self.embedding = TeluguEmbeddingLayer(vocab_size)
        self.encoder = MorphologicalEncoder()
        self.attention = SandhiAwareAttention()
        self.kg = KnowledgeGraphMemory()
        self.decoder = RuleIntegratedDecoder(vocab_size=vocab_size)
        
    def forward(self, x):
        # Embed input
        embedded = self.embedding(x)
        
        # Encode
        encoded = self.encoder(embedded)
        
        # Apply attention
        attended = self.attention(encoded)
        
        # Enhance with knowledge
        knowledge_enhanced = self.kg(attended)
        
        # Decode
        logits = self.decoder(embedded, knowledge_enhanced)
        
        return logits
    
    def generate(self, input_ids, max_length=config.max_seq_len, temperature=config.temperature, top_k=config.top_k):
        """Generate text sequence"""
        self.eval()
        with torch.no_grad():
            generated = input_ids.clone()
            
            for _ in range(max_length - input_ids.size(1)):
                # Forward pass
                logits = self.forward(generated)[:, -1, :] / temperature
                
                # Apply top-k filtering
                if top_k > 0:
                    top_k_logits, top_k_indices = torch.topk(logits, top_k)
                    logits = torch.full_like(logits, float('-inf'))
                    logits.scatter_(1, top_k_indices, top_k_logits)
                
                # Sample next token
                probs = F.softmax(logits, dim=-1)
                next_token = torch.multinomial(probs, 1)
                
                # Append to generated sequence
                generated = torch.cat([generated, next_token], dim=-1)
                
                # Stop if EOS token is generated
                if next_token.item() == 3:  # EOS token
                    break
            
            return generated

# -----------------------------------------
# Training Utilities
# -----------------------------------------
def load_telugu_data(data_dir):
    """Load Telugu text data from directory"""
    texts = []
    
    # Look for text files in the directory
    for filename in os.listdir(data_dir):
        if filename.endswith('.txt'):
            with open(os.path.join(data_dir, filename), 'r', encoding='utf-8') as f:
                texts.extend([line.strip() for line in f if line.strip()])
    
    return texts

def create_learning_rate_scheduler(optimizer, warmup_steps=config.warmup_steps):
    """Create learning rate scheduler with warmup"""
    def lr_lambda(step):
        if step < warmup_steps:
            return float(step) / float(max(1, warmup_steps))
        return 1.0 / float(max(1, step - warmup_steps)) ** 0.5
    
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

def save_checkpoint(model, optimizer, scheduler, tokenizer, epoch, loss, path):
    """Save training checkpoint"""
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
        'loss': loss,
        'tokenizer_vocab': tokenizer.vocab,
        'tokenizer_vocab_size': tokenizer.vocab_size
    }, path)

def load_checkpoint(model, optimizer, scheduler, tokenizer, path):
    """Load training checkpoint"""
    checkpoint = torch.load(path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    if scheduler and checkpoint['scheduler_state_dict']:
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    
    tokenizer.vocab = checkpoint['tokenizer_vocab']
    tokenizer.vocab_size = checkpoint['tokenizer_vocab_size']
    tokenizer.inverse_vocab = {v: k for k, v in tokenizer.vocab.items()}
    
    return checkpoint['epoch'], checkpoint['loss']

# -----------------------------------------
# Training Loop
# -----------------------------------------
def train_telugunet():
    """Main training function"""
    print("Loading Telugu data...")
    texts = load_telugu_data(config.data_dir)
    print(f"Loaded {len(texts)} text samples")
    
    # Initialize tokenizer and build vocabulary
    tokenizer = TeluguTokenizer()
    tokenizer.build_vocab(texts)
    print(f"Built vocabulary with {len(tokenizer.vocab)} tokens")
    
    # Create dataset and dataloader
    dataset = TeluguDataset(texts, tokenizer)
    dataloader = DataLoader(
        dataset, 
        batch_size=config.batch_size, 
        shuffle=True,
        num_workers=2,
        pin_memory=True
    )
    
    # Initialize model
    model = TeluguNet(vocab_size=len(tokenizer.vocab)).to(device)
    
    # Loss function and optimizer
    criterion = nn.CrossEntropyLoss(ignore_index=tokenizer.vocab['<PAD>'])
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    scheduler = create_learning_rate_scheduler(optimizer)
    
    # Training variables
    start_epoch = 0
    best_loss = float('inf')
    
    # Load checkpoint if exists
    checkpoint_path = os.path.join(config.checkpoint_dir, "latest_checkpoint.pth")
    if os.path.exists(checkpoint_path):
        print("Loading checkpoint...")
        start_epoch, best_loss = load_checkpoint(
            model, optimizer, scheduler, tokenizer, checkpoint_path
        )
        print(f"Resumed from epoch {start_epoch} with loss {best_loss}")
    
    print("Starting training...")
    for epoch in range(start_epoch, config.num_epochs):
        model.train()
        total_loss = 0
        start_time = time.time()
        
        for batch_idx, (input_ids, target_ids) in enumerate(dataloader):
            # Move data to device
            input_ids = input_ids.to(device)
            target_ids = target_ids.to(device)
            
            # Forward pass
            optimizer.zero_grad()
            logits = model(input_ids)
            
            # Calculate loss
            loss = criterion(
                logits.view(-1, logits.size(-1)), 
                target_ids.view(-1)
            )
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
            
            # Update weights
            optimizer.step()
            scheduler.step()
            
            total_loss += loss.item()
            
            # Print progress
            if batch_idx % 100 == 0:
                elapsed = time.time() - start_time
                print(f'Epoch {epoch+1}/{config.num_epochs} | '
                      f'Batch {batch_idx}/{len(dataloader)} | '
                      f'Loss: {loss.item():.4f} | '
                      f'Elapsed: {elapsed:.2f}s')
        
        # Calculate average loss for the epoch
        avg_loss = total_loss / len(dataloader)
        print(f'Epoch {epoch+1} completed | Average Loss: {avg_loss:.4f}')
        
        # Save checkpoint
        save_checkpoint(
            model, optimizer, scheduler, tokenizer, 
            epoch + 1, avg_loss, 
            os.path.join(config.checkpoint_dir, "latest_checkpoint.pth")
        )
        
        # Save best model
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), config.model_save_path)
            print(f"New best model saved with loss: {best_loss:.4f}")
        
        # Generate sample text
        if epoch % 2 == 0:
            model.eval()
            with torch.no_grad():
                test_text = "భారతదేశం"  # "India" in Telugu
                test_tokens = tokenizer.encode(test_text)
                test_input = torch.tensor([test_tokens[:-1]], device=device)
                
                generated = model.generate(test_input, max_length=20)
                generated_text = tokenizer.decode(generated[0].cpu().numpy())
                
                print(f"Sample generation: {test_text} -> {generated_text}")
    
    print("Training completed!")
    return model, tokenizer

# -----------------------------------------
# Main Execution
# -----------------------------------------
if __name__ == "__main__":
    # Start training
    model, tokenizer = train_telugunet()
    
    # Save final model and tokenizer
    torch.save(model.state_dict(), config.model_save_path)
    tokenizer.save("/kaggle/working/tokenizer.json")
    
    print("Model and tokenizer saved successfully!")
