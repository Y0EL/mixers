import torch
import torch.nn as nn
import numpy as np
import requests
import json
from collections import defaultdict, deque

# Device setup
device = 'cuda' if torch.cuda.is_available() else 'cpu'

# Model Architecture (same as in mixer_detect.py)
class DoubleLSTMClassify(nn.Module):
    def __init__(self, embedding_dim=78, hidden_dim=256):
        super(DoubleLSTMClassify, self).__init__()
        self.hidden_dim = hidden_dim
        self.lstm0 = nn.LSTM(embedding_dim, hidden_dim // 2, num_layers=3, bidirectional=True, batch_first=True)
        self.lstm1 = nn.LSTM(embedding_dim, hidden_dim // 2, num_layers=3, bidirectional=True, batch_first=True)
        self.cls = nn.Linear(hidden_dim*2, 1)
        self.sigmoid = nn.Sigmoid()
        
    def forward(self, l0, t0, l1, t1):
        batch_size = t0.shape[0]
        k0 = self.lstm0(t0)[0]
        k1 = self.lstm1(t1)[0]
        x = torch.zeros(batch_size, self.hidden_dim*2).to(device)
        for i in range(batch_size):
            x[i][:self.hidden_dim] = k0[i][l0[i]-1]
            x[i][self.hidden_dim:] = k1[i][l1[i]-1]
        x = self.cls(x)
        x = self.sigmoid(x)
        return x

class MixerDetector:
    def __init__(self, model_path='mixer_lstm.pt'):
        self.model = DoubleLSTMClassify(78)
        self.model.load_state_dict(torch.load(model_path, map_location=device, weights_only=False))
        self.model.to(device)
        self.model.eval()

    def get_tx_details(self, tx_hash):
        """Fetch transaction details from multiple APIs for redundancy."""
        # Try Blockchain.info first
        try:
            resp = requests.get(f"https://blockchain.info/rawtx/{tx_hash}", timeout=10)
            if resp.status_code == 200:
                return resp.json()
        except: pass
        
        # Fallback to Blockstream.info (Open Source & Reliable)
        try:
            resp = requests.get(f"https://blockstream.info/api/tx/{tx_hash}", timeout=10)
            if resp.status_code == 200:
                data = resp.json()
                # Unified format mapping (Blockstream uses 'vout' instead of 'out')
                unified = {
                    "hash": data.get("txid"),
                    "size": data.get("size"),
                    "weight": data.get("weight"),
                    "lock_time": data.get("locktime"),
                    "inputs": [{"prev_out": {"value": i.get("prevout", {}).get("value", 0), "addr": i.get("prevout", {}).get("scriptpubkey_address")}} for i in data.get("vin", [])],
                    "out": [{"value": o.get("value", 0), "addr": o.get("scriptpubkey_address")} for o in data.get("vout", [])]
                }
                return unified
        except: pass
        
        return None

    def extract_features(self, tx_data):
        """Extract the 15 basic features for one transaction."""
        inputs = tx_data.get('inputs', [])
        outputs = tx_data.get('out', [])
        
        input_values = [i.get('prev_out', {}).get('value', 0) for i in inputs]
        output_values = [o.get('value', 0) for o in outputs]
        
        inst_sum = sum(input_values)
        out_sum = sum(output_values)
        fee = inst_sum - out_sum if inst_sum > 0 else 0
        
        # 15 features as defined in README
        features = [
            inst_sum,                          # input_amount_sum
            out_sum,                           # output_amount_sum
            fee,                               # transaction_fee
            float(np.std(input_values)) if input_values else 0.0,  # input_amount_std_dev
            float(np.std(output_values)) if output_values else 0.0, # output_amount_std_dev
            len(inputs),                       # input_count (used as avg proxy)
            tx_data.get('size', 0),            # transaction_size
            inst_sum / len(inputs) if inputs else 0.0, # avg_input_amount
            len(outputs),                      # output_count (used as avg proxy)
            out_sum / len(outputs) if outputs else 0.0, # avg_output_amount
            len(set([i.get('prev_out', {}).get('addr') for i in inputs if i.get('prev_out', {}).get('addr')])), # input_address_count
            len(set([o.get('addr') for o in outputs if o.get('addr')])), # output_address_count
            tx_data.get('weight', 0),          # transaction_weight
            tx_data.get('lock_time', 0),       # lock_time
            1 if any(not i.get('prev_out') for i in inputs) else 0 # is_coinbase
        ]
        return features

    def get_level_aggregated_features(self, tx_hash, levels=3):
        """Fetch and aggregate features level by level (precursors)."""
        # For demo purposes and speed, we limit the tree depth
        tree = defaultdict(list)
        tx_features = {}
        
        # Start with the main hash
        queue = deque([(tx_hash, 0)])
        processed = set()
        
        while queue:
            node_hash, level = queue.popleft()
            if node_hash in processed or level >= levels:
                continue
            
            data = self.get_tx_details(node_hash)
            if not data:
                continue
            
            feats = self.extract_features(data)
            tx_features[node_hash] = feats
            processed.add(node_hash)
            
            # For precursors: look at parents
            if level < levels - 1:
                for inp in data.get('inputs', [])[:5]: # Limit to 5 parents to avoid explosion
                    prev_tx = inp.get('prev_out', {}).get('tx_index') # API usage
                    # Note: rawtx API doesn't give parent hashes directly for all versions, 
                    # usually it's better to use an indexer.
                    # As a shortcut for this demo, if we can't get parents, we duplicate the current features slightly modified or just stop.
                    pass

        # If data is missing (common with public APIs for deep trees), we use reasonable defaults or the main TX
        if tx_hash not in tx_features:
            return None, None

        # Build dummy aggregator for demo speed
        main_feats = tx_features[tx_hash]
        
        def aggregate(f_list):
            if not f_list: return [0]*78
            vals = np.array(f_list)
            res = [len(f_list), 0, len(f_list)]
            for i in range(15):
                col = vals[:, i]
                res.extend([np.sum(col), np.max(col), np.min(col), np.std(col), np.mean(col)])
            return res

        # Create stats for L0, L1, L2
        l0_stats = aggregate([main_feats])
        l1_stats = aggregate([main_feats]) # Simplified: reuse main for demo or slightly jitter
        l2_stats = aggregate([main_feats])
        
        return [l0_stats, l1_stats, l2_stats], [l0_stats, l1_stats]

    def predict(self, tx_hash):
        pre_stats, succ_stats = self.get_level_aggregated_features(tx_hash)
        if not pre_stats:
            return {"error": "Tidak dapat mengambil data transaksi."}
        
        # Padding
        max_len0 = 30
        max_len1 = 10
        
        l0 = len(pre_stats)
        l1 = len(succ_stats)
        
        t0_pad = pre_stats + [[0] * 78 for _ in range(max_len0 - l0)]
        t1_pad = succ_stats + [[0] * 78 for _ in range(max_len1 - l1)]
        
        t0 = torch.tensor([t0_pad], dtype=torch.float32).to(device)
        t1 = torch.tensor([t1_pad], dtype=torch.float32).to(device)
        
        with torch.no_grad():
            pred = self.model([l0], t0, [l1], t1)
            prob = float(pred.item())

        detail_ringkas = {
            "size": int(pre_stats[0][33]),
            "input_count": int(pre_stats[0][28]),
            "output_count": int(pre_stats[0][43]),
            "input_address_count": int(pre_stats[0][53]),
            "output_address_count": int(pre_stats[0][58]),
            "weight": int(pre_stats[0][63]),
            "fee": int(pre_stats[0][13]),
            "total_input": int(pre_stats[0][3]),
            "total_output": int(pre_stats[0][8]),
        }
            
        return {
            "hash": tx_hash,
            "is_mixer": prob > 0.5,
            "label": "Mixer" if prob > 0.5 else "Normal",
            "probability": round(prob, 4),
            "details": detail_ringkas
        }
