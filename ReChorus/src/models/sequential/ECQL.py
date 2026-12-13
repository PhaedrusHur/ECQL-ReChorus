# -*- coding: UTF-8 -*-
""" ECQL: Evidential Conservative Q-Learning for Top-k Recommendation.

A ReChorus adaptation of
	"Looking into User's Long-term Interests through the Lens of
	 Conservative Evidential Learning" (ICLR'2025)
to the implicit-feedback Top-k protocol of ReChorus.

Components kept from the paper:
	1. Sequential State Encoder (SSE): a GRU aggregates the interaction
	   history (the sliding window W_t) into the environment state s_t.
	2. Action network: a Gaussian policy pi(a|s_t); its mean is the latent
	   user-interest representation used to score items.
	3. Evidence network: a Dirichlet evidence head over K relevance levels.
	   It yields the predicted rating (exploitation) and the vacuity
	   (evidence-based uncertainty, exploration).
	4. Evidential loss Eq.(8): the evidence is trained with a variance-aware
	   MSE objective over pseudo relevance labels.
	5. Conservative behaviour regularisation: the action is anchored to the
	   behaviour action a_beta derived from the user's latest interaction,
	   which prevents evidential exploration from drifting away from the
	   user's current interests (the conservative view of ECQL).
	6. Uncertainty-aware ranking (Eq.2): score = rating_hat + lambda * vacuity.

The off-policy CQL actor-critic loop of the original paper requires an
interactive / replay environment and ratings, which the static Top-k benchmark
does not provide; its conservative effect is therefore instantiated as the
behaviour-anchored policy regulariser above. Ablation switches are exposed.

CMD example:
	python main.py --model_name ECQL --emb_size 64 --hidden_size 64 \
		--lambda_u 0.1 --dataset Grocery_and_Gourmet_Food
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.BaseModel import SequentialModel


class ECQL(SequentialModel):
	reader = 'SeqReader'
	runner = 'BaseRunner'
	extra_log_args = ['emb_size', 'hidden_size', 'lambda_u', 'cql_alpha']

	@staticmethod
	def parse_model_args(parser):
		parser.add_argument('--emb_size', type=int, default=64,
							help='Size of item / action embedding vectors.')
		parser.add_argument('--hidden_size', type=int, default=64,
							help='Size of the GRU state and of the action vector.')
		parser.add_argument('--num_rating', type=int, default=5,
							help='Number of relevance levels K of the Dirichlet evidence.')
		parser.add_argument('--lambda_u', type=float, default=0.1,
							help='Weight of the evidential uncertainty (vacuity) bonus.')
		parser.add_argument('--evi_weight', type=float, default=0.1,
							help='Weight of the evidential loss.')
		parser.add_argument('--cql_alpha', type=float, default=0.1,
							help='Weight of the conservative behaviour regulariser.')
		parser.add_argument('--use_evidential', type=int, default=1,
							help='1: add the vacuity exploration bonus (ablation switch).')
		parser.add_argument('--use_conservative', type=int, default=1,
							help='1: add the conservative behaviour regulariser (ablation switch).')
		parser.add_argument('--use_dot', type=int, default=1,
							help='1: add a collaborative dot-product residual to the evidential rating.')
		parser.add_argument('--rating_scale', type=float, default=1.0,
							help='Scale of the evidential rating in the ranking score.')
		parser.add_argument('--encoder', type=str, default='gru',
							help='State encoder: gru (default) or sasrec (self-attention).')
		parser.add_argument('--num_layers', type=int, default=2,
							help='Number of self-attention layers when encoder=sasrec.')
		parser.add_argument('--num_heads', type=int, default=2,
							help='Number of attention heads when encoder=sasrec.')
		return SequentialModel.parse_model_args(parser)

	def __init__(self, args, corpus):
		super().__init__(args, corpus)
		self.emb_size = args.emb_size
		self.hidden_size = args.hidden_size
		self.num_rating = args.num_rating
		self.lambda_u = args.lambda_u
		self.evi_weight = args.evi_weight
		self.cql_alpha = args.cql_alpha
		self.use_evidential = args.use_evidential
		self.use_conservative = args.use_conservative
		self.use_dot = args.use_dot
		self.rating_scale = args.rating_scale
		self.encoder = args.encoder
		self.num_layers = args.num_layers
		self.num_heads = args.num_heads
		self._define_params()
		self.apply(self.init_weights)

	def _define_params(self):
		# item pool
		self.i_embeddings = nn.Embedding(self.item_num, self.emb_size)
		# 1) sequential state encoder (SSE)
		if self.encoder == 'gru':
			self.rnn = nn.GRU(input_size=self.emb_size, hidden_size=self.hidden_size, batch_first=True)
		else:
			from utils import layers
			self.max_his = self.history_max
			self.len_range = torch.from_numpy(np.arange(self.max_his))
			self.p_embeddings = nn.Embedding(self.max_his + 1, self.emb_size)
			self.transformer_block = nn.ModuleList([
				layers.TransformerLayer(d_model=self.emb_size, d_ff=self.emb_size,
										n_heads=self.num_heads, dropout=self.dropout, kq_same=False)
				for _ in range(self.num_layers)
			])
		# 2) Gaussian action (policy) network
		self.action_mu = nn.Linear(self.hidden_size, self.hidden_size)
		self.action_logstd = nn.Linear(self.hidden_size, self.hidden_size)
		# behaviour-policy action, built from the most recent interaction
		self.behaviour_proj = nn.Linear(self.emb_size, self.hidden_size)
		# 3) evidence network: (action, item) -> evidence over K relevance levels
		self.evidence_net = nn.Sequential(
			nn.Linear(self.hidden_size + self.emb_size, self.hidden_size),
			nn.ReLU(),
			nn.Linear(self.hidden_size, self.num_rating),
		)

	def _encode_state(self, history, lengths):
		if self.encoder == 'sasrec':
			valid = (history > 0).long()
			his_vectors = self.i_embeddings(history)
			seq_len = history.shape[1]
			position = (lengths[:, None] - self.len_range[None, :seq_len].to(history.device)) * valid
			his_vectors = his_vectors + self.p_embeddings(position)
			mask = torch.from_numpy(np.tril(np.ones((1, 1, seq_len, seq_len), dtype=int))).to(history.device)
			for block in self.transformer_block:
				his_vectors = block(his_vectors, mask)
			his_vectors = his_vectors * valid[:, :, None].float()
			batch = history.shape[0]
			return his_vectors[torch.arange(batch, device=history.device), lengths - 1, :]
		his_vectors = self.i_embeddings(history)
		sort_len, sort_idx = torch.topk(lengths, k=len(lengths))
		packed = nn.utils.rnn.pack_padded_sequence(
			his_vectors.index_select(0, sort_idx), sort_len.cpu(), batch_first=True)
		_, hidden = self.rnn(packed, None)
		unsort_idx = torch.topk(sort_idx, k=len(lengths), largest=False)[1]
		return hidden[-1].index_select(0, unsort_idx)

	def _evidence(self, action, item_vectors):
		"""Dirichlet evidence for every candidate item."""
		action = action[:, None, :].expand(-1, item_vectors.shape[1], -1)
		hidden = self.evidence_net(torch.cat([action, item_vectors], dim=-1))
		evidence = F.softplus(hidden).clamp(max=10.0)  # [B, C, K]
		alpha = evidence + 1.0
		strength = alpha.sum(dim=-1, keepdim=True)
		probs = alpha / strength
		levels = torch.arange(1, self.num_rating + 1, device=action.device).float()
		rating = (probs * levels).sum(dim=-1)
		vacuity = self.num_rating / strength.squeeze(-1)
		return probs, strength.squeeze(-1), rating, vacuity

	def forward(self, feed_dict):
		state = self._encode_state(feed_dict['history_items'], feed_dict['lengths'])
		mu = self.action_mu(state)
		if self.training:
			log_std = self.action_logstd(state).clamp(-5.0, 1.0)
			action = mu + torch.randn_like(mu) * log_std.exp()
		else:
			action = mu

		item_vectors = self.i_embeddings(feed_dict['item_id'])  # [B, C, E]
		probs, strength, rating, vacuity = self._evidence(action, item_vectors)
		rating = rating * self.rating_scale
		if self.use_dot:
			# explicit collaborative signal, as in classic sequential recommenders
			rating = rating + (mu[:, None, :] * item_vectors).sum(dim=-1)

		# uncertainty-aware ranking score (Eq.2): exploitation + exploration
		prediction = rating + self.lambda_u * vacuity if self.use_evidential else rating

		out_dict = {
			'prediction': prediction,
			'probs': probs,
			'strength': strength,
			'action': mu,
		}
		if self.use_conservative:
			last_items = torch.gather(
				feed_dict['history_items'], 1,
				(feed_dict['lengths'] - 1).clamp(min=0).unsqueeze(-1)).squeeze(-1)
			out_dict['a_beta'] = self.behaviour_proj(self.i_embeddings(last_items))
		return out_dict

	def loss(self, out_dict):
		predictions = out_dict['prediction']
		pos_pred, neg_pred = predictions[:, 0], predictions[:, 1:]
		neg_softmax = (neg_pred - neg_pred.max()).softmax(dim=1)
		loss = -(((pos_pred[:, None] - neg_pred).sigmoid() * neg_softmax).sum(dim=1)
				 ).clamp(min=1e-8, max=1 - 1e-8).log().mean()

		if self.use_evidential:
			# Eq.(8): variance-aware evidential loss on pseudo relevance labels
			probs, strength = out_dict['probs'], out_dict['strength']
			batch, cand, k = probs.shape
			labels = torch.zeros(batch, cand, k, device=probs.device)
			labels[:, 1:, 0] = 1.0
			labels[:, 0, k - 1] = 1.0
			mse = ((labels - probs) ** 2).sum(dim=-1)
			var = (probs * (1 - probs) / (strength + 1).unsqueeze(-1)).sum(dim=-1)
			loss = loss + self.evi_weight * (mse + var).mean()

		if self.use_conservative:
			# conservative behaviour regularisation: stay close to current interests
			loss = loss + self.cql_alpha * ((out_dict['action'] - out_dict['a_beta']) ** 2).mean()
		return loss
