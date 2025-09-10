"""Time-series Generative Adversarial Networks (TimeGAN) Codebase.

Reference: Jinsung Yoon, Daniel Jarrett, Mihaela van der Schaar, 
"Time-series Generative Adversarial Networks," 
Neural Information Processing Systems (NeurIPS), 2019.

Paper link: https://papers.nips.cc/paper/8789-time-series-generative-adversarial-networks

Last updated Date: April 24th 2020
Code author: Jinsung Yoon (jsyoon0823@gmail.com)

-----------------------------

utils.py

(1) train_test_divide: Divide train and test data for both original and synthetic data.
(2) extract_time: Returns Maximum sequence length and each sequence length.
(3) rnn_cell: Basic RNN Cell.
(4) random_generator: random vector generator
(5) batch_generator: mini-batch generator
"""

## Necessary Packages
import numpy as np
import tensorflow as tf
import tensorflow.compat.v1 as tf1


def train_test_divide (data_x, data_x_hat, data_t, data_t_hat, train_rate = 0.8):
  """Divide train and test data for both original and synthetic data.
  
  AÇIKLAMA: Hem orijinal hem sentetik veriyi train/test olarak böler.
  Bu, discriminative ve predictive metriklerin hesaplanması için gereklidir.
  Overfitting'i önlemek için test seti ayrı tutulur.
  
  Args:
    - data_x: original data - orijinal zaman serisi verileri
    - data_x_hat: generated data - sentetik zaman serisi verileri  
    - data_t: original time - orijinal sequence uzunlukları
    - data_t_hat: generated time - sentetik sequence uzunlukları
    - train_rate: ratio of training data - train/test oranı (default 80/20)
    
  Returns:
    8 ayrı liste: train_x, train_x_hat, test_x, test_x_hat, train_t, train_t_hat, test_t, test_t_hat
  """
  # Orijinal veri için train/test bölümü
  no = len(data_x)
  idx = np.random.permutation(no)  # Random shuffle
  train_idx = idx[:int(no*train_rate)]      # İlk %80
  test_idx = idx[int(no*train_rate):]       # Son %20
    
  # Orijinal verinin train/test split'i
  train_x = [data_x[i] for i in train_idx]
  test_x = [data_x[i] for i in test_idx]
  train_t = [data_t[i] for i in train_idx]
  test_t = [data_t[i] for i in test_idx]      
    
  # Sentetik veri için train/test bölümü (aynı mantık)
  no = len(data_x_hat)
  idx = np.random.permutation(no)  # Bağımsız shuffle
  train_idx = idx[:int(no*train_rate)]
  test_idx = idx[int(no*train_rate):]
  
  # Sentetik verinin train/test split'i
  train_x_hat = [data_x_hat[i] for i in train_idx]
  test_x_hat = [data_x_hat[i] for i in test_idx]
  train_t_hat = [data_t_hat[i] for i in train_idx]
  test_t_hat = [data_t_hat[i] for i in test_idx]
  
  return train_x, train_x_hat, test_x, test_x_hat, train_t, train_t_hat, test_t, test_t_hat


def extract_time (data):
  """Returns Maximum sequence length and each sequence length.
  
  AÇIKLAMA: Variable-length sequences için zaman bilgilerini çıkarır.
  TimeGAN farklı uzunluktaki zaman serilerini destekler. Bu fonksiyon:
  - Her sequence'ın uzunluğunu hesaplar
  - En uzun sequence'ı bulur (padding için gerekli)
  
  Args:
    - data: original data [list of arrays] - her element [seq_len, features]
    
  Returns:
    - time: extracted time information [list] - her sequence'ın uzunluğu
    - max_seq_len: maximum sequence length [int] - en uzun sequence uzunluğu
  """
  time = list()
  max_seq_len = 0
  for i in range(len(data)):
    # Her sequence'ın uzunluğunu al (ilk dimension)
    seq_len = len(data[i][:,0])
    max_seq_len = max(max_seq_len, seq_len)  # En uzunu güncelle
    time.append(seq_len)  # Bu sequence'ın uzunluğunu kaydet
    
  return time, max_seq_len


def rnn_cell(module_name, hidden_dim):
  """Basic RNN Cell.
  
  AÇIKLAMA: TimeGAN'da kullanılacak RNN hücresini oluşturur. 3 farklı tip desteklenir:
  - GRU: Gated Recurrent Unit (hafif, hızlı)
  - LSTM: Long Short-Term Memory (klasik, güçlü)  
  - LSTMLN: Layer Normalized LSTM (training stability için)
    
  Args:
    - module_name: gru, lstm, or lstmLN - RNN tipi
    - hidden_dim: hidden dimension - gizli katman boyutu
    
  Returns:
    - rnn_cell: RNN Cell - TensorFlow RNN hücresi
  """
  assert module_name in ['gru','lstm','lstmLN']
  
  # Use TensorFlow 1.x compatible RNN cells
  # GRU - Daha az parametre, daha hızlı eğitim
  if (module_name == 'gru'):
    from tensorflow.python.ops import rnn_cell_impl
    rnn_cell = rnn_cell_impl.GRUCell(num_units=hidden_dim, activation=tf.nn.tanh)
  # LSTM - Klasik, long-term dependencies için güçlü
  elif (module_name == 'lstm'):
    from tensorflow.python.ops import rnn_cell_impl
    rnn_cell = rnn_cell_impl.BasicLSTMCell(num_units=hidden_dim, activation=tf.nn.tanh)
  # LSTM Layer Normalization - Training stability için normalize edilmiş
  elif (module_name == 'lstmLN'):
    from tensorflow.python.ops import rnn_cell_impl
    rnn_cell = rnn_cell_impl.LayerNormBasicLSTMCell(num_units=hidden_dim, activation=tf.nn.tanh)
  return rnn_cell


def random_generator (batch_size, z_dim, T_mb, max_seq_len):
  """Random vector generation.
  
  AÇIKLAMA: Generator network için random noise vektörleri üretir.
  Variable-length sequences için padding stratejisi uygular:
  - Her sequence kendi uzunluğu kadar noise alır
  - Uniform [0,1] dağılımından sample'lar
  - Padding ile max_seq_len'e tamamlanır
  
  Args:
    - batch_size: size of the random vector - batch boyutu
    - z_dim: dimension of random vector - noise vektör boyutu
    - T_mb: time information for the random vector - her sequence'ın uzunluğu
    - max_seq_len: maximum sequence length - padding için max uzunluk
    
  Returns:
    - Z_mb: generated random vector [list] - üretilen noise vektörleri
  """
  Z_mb = list()
  for i in range(batch_size):
    # Max uzunlukta zero-padded array oluştur
    temp = np.zeros([max_seq_len, z_dim])
    # Bu sequence'ın gerçek uzunluğu kadar uniform noise üret
    temp_Z = np.random.uniform(0., 1, [T_mb[i], z_dim])
    # Gerçek uzunluk kadarını doldur, geri kalanı sıfır kalır (padding)
    temp[:T_mb[i],:] = temp_Z
    # AÇIKLAMA: Sadece gerçek uzunluk kadarını ekle (padding'siz)
    Z_mb.append(temp_Z)  # temp yerine temp_Z - padding'i kaldır
  return Z_mb


def batch_generator(data, time, batch_size):
  """Mini-batch generator.
  
  AÇIKLAMA: Eğitim için mini-batch'ler oluşturur. Stochastic gradient descent
  için gereklidir. Random sampling ile batch'leri oluşturarak:
  - Memory kullanımını kontrol eder
  - Gradient noise ekler (regularization etkisi)
  - Parallelization imkanı sağlar
  
  Args:
    - data: time-series data [list] - tüm zaman serisi verileri
    - time: time information [list] - her sequence'ın uzunluk bilgisi
    - batch_size: the number of samples in each batch - batch boyutu
    
  Returns:
    - X_mb: time-series data in each batch [list] - seçilen batch verileri
    - T_mb: time information in each batch [list] - seçilen batch uzunlukları
  """
  no = len(data)
  # Random permutation ile batch_size kadar index seç
  idx = np.random.permutation(no)
  train_idx = idx[:batch_size]  # İlk batch_size kadarını al
            
  # Seçilen index'lerdeki veri ve zaman bilgilerini al
  X_mb = list(data[i] for i in train_idx)
  T_mb = list(time[i] for i in train_idx)
  
  return X_mb, T_mb