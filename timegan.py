"""Time-series Generative Adversarial Networks (TimeGAN) Codebase.

Reference: Jinsung Yoon, Daniel Jarrett, Mihaela van der Schaar, 
"Time-series Generative Adversarial Networks," 
Neural Information Processing Systems (NeurIPS), 2019.

Paper link: https://papers.nips.cc/paper/8789-time-series-generative-adversarial-networks

Last updated Date: April 24th 2020
Code author: Jinsung Yoon (jsyoon0823@gmail.com)

-----------------------------

timegan.py

Note: Use original data as training set to generater synthetic data (time-series)
"""

# Necessary Packages
import tensorflow as tf
import numpy as np
from utils import extract_time, rnn_cell, random_generator, batch_generator

# TensorFlow 2.x compatibility
tf.compat.v1.disable_eager_execution()
import tensorflow.compat.v1 as tf1


def timegan (ori_data, parameters):
  """TimeGAN function.
  
  Use original data as training set to generater synthetic data (time-series)
  
  Args:
    - ori_data: original time-series data
    - parameters: TimeGAN network parameters
    
  Returns:
    - generated_data: generated time-series data
  """
  # Initialization on the Graph
  # TensorFlow grafiğini temizle - her çalıştırmada yeni bir graf oluştur
  tf1.reset_default_graph()

  # Basic Parameters
  # Veri boyutlarını çıkar: (sample sayısı, sequence uzunluğu, feature sayısı)
  no, seq_len, dim = np.asarray(ori_data).shape
    
  # Maximum sequence length and each sequence length
  # Her sequence'ın uzunluğunu ve maksimum uzunluğu hesapla (variable-length sequences için)
  ori_time, max_seq_len = extract_time(ori_data)
  
  def MinMaxScaler(data):
    """Min-Max Normalizer.
    
    Args:
      - data: raw data
      
    Returns:
      - norm_data: normalized data
      - min_val: minimum values (for renormalization)
      - max_val: maximum values (for renormalization)
    """    
    # Her feature için minimum değeri bul (tüm sample ve time step'ler boyunca)
    min_val = np.min(np.min(data, axis = 0), axis = 0)
    # Minimum değeri çıkararak veriyi 0'dan başlat
    data = data - min_val
      
    # Her feature için maksimum değeri bul
    max_val = np.max(np.max(data, axis = 0), axis = 0)
    # [0,1] aralığına normalize et (1e-7 division by zero'yu önler)
    norm_data = data / (max_val + 1e-7)
      
    return norm_data, min_val, max_val
  
  # Normalization
  # Veriyi [0,1] aralığına normalize et - daha sonra denormalize etmek için min/max değerleri sakla
  ori_data, min_val, max_val = MinMaxScaler(ori_data)
              
  ## Build a RNN networks          
  
  # Network Parameters
  # Kullanıcı tarafından verilen hiperparametreler
  hidden_dim   = parameters['hidden_dim']   # RNN gizli katman boyutu
  num_layers   = parameters['num_layer']    # RNN katman sayısı
  iterations   = parameters['iterations']   # Eğitim iterasyon sayısı
  batch_size   = parameters['batch_size']   # Mini-batch boyutu
  module_name  = parameters['module']       # RNN tipi (GRU/LSTM/LSTMLN)
  z_dim        = dim                        # Random noise boyutu (feature sayısı kadar)
  gamma        = 1                          # Adversarial loss ağırlığı
    
  # Input place holders
  # TensorFlow placeholder'ları - eğitim sırasında veri beslemek için
  X = tf1.placeholder(tf.float32, [None, max_seq_len, dim], name = "myinput_x")    # Gerçek zaman serisi verisi
  Z = tf1.placeholder(tf.float32, [None, max_seq_len, z_dim], name = "myinput_z")  # Random noise vektörü
  T = tf1.placeholder(tf.int32, [None], name = "myinput_t")                        # Her sequence'ın uzunluk bilgisi
  
  def embedder (X, T):
    """Embedding network between original feature space to latent space.
    
    AÇIKLAMA: Bu ağ, gerçek zaman serisi verisini (X) gizli uzaya (H) dönüştürür.
    Autoencoder'ın encoder kısmı gibi çalışır. RNN kullanır çünkü temporal 
    dependencies'i koruması gerekir.
    
    Args:
      - X: input time-series features [batch_size, seq_len, dim]
      - T: input time information [batch_size] - her sequence'ın uzunluğu
      
    Returns:
      - H: embeddings [batch_size, seq_len, hidden_dim] - gizli uzay temsili
    """
    with tf1.variable_scope("embedder", reuse = tf1.AUTO_REUSE):
      # Multi-layer RNN oluştur (GRU/LSTM/LSTMLN)
      from tensorflow.python.ops import rnn_cell_impl
      cells = [rnn_cell(module_name, hidden_dim) for _ in range(num_layers)]
      e_cell = rnn_cell_impl.MultiRNNCell(cells)
      # RNN'i çalıştır - variable length sequences için sequence_length kullan
      e_outputs, e_last_states = tf1.nn.dynamic_rnn(e_cell, X, dtype=tf.float32, sequence_length = T)
      # RNN output'unu hidden_dim boyutuna project et ve sigmoid ile [0,1] aralığına getir
      H = tf.keras.layers.Dense(hidden_dim, activation=tf.nn.sigmoid)(e_outputs)     
    return H
      
  def recovery (H, T):   
    """Recovery network from latent space to original space.
    
    AÇIKLAMA: Bu ağ, gizli uzay temsilini (H) tekrar orijinal veri uzayına (X̃) 
    dönüştürür. Autoencoder'ın decoder kısmı gibi çalışır. Embedder ile birlikte
    e(r(H)) ≈ H reconstruction loss'unu minimize eder.
    
    Args:
      - H: latent representation [batch_size, seq_len, hidden_dim]
      - T: input time information [batch_size] - her sequence'ın uzunluğu
      
    Returns:
      - X_tilde: recovered data [batch_size, seq_len, dim] - yeniden oluşturulan veri
    """     
    with tf1.variable_scope("recovery", reuse = tf1.AUTO_REUSE):       
      # Multi-layer RNN oluştur (embedder ile aynı mimari)
      from tensorflow.python.ops import rnn_cell_impl
      cells = [rnn_cell(module_name, hidden_dim) for _ in range(num_layers)]
      r_cell = rnn_cell_impl.MultiRNNCell(cells)
      # RNN'i çalıştır
      r_outputs, r_last_states = tf1.nn.dynamic_rnn(r_cell, H, dtype=tf.float32, sequence_length = T)
      # Hidden space'den original feature space'e project et
      X_tilde = tf.keras.layers.Dense(dim, activation=tf.nn.sigmoid)(r_outputs) 
    return X_tilde
    
  def generator (Z, T):  
    """Generator function: Generate time-series data in latent space.
    
    AÇIKLAMA: Bu ağ, random noise'dan (Z) gizli uzayda sentetik temsil (Ê) üretir.
    ÖNEMLİ: Klasik GAN'lardan farklı olarak doğrudan X üretmez, H uzayında çalışır!
    Bu, TimeGAN'ın temel yeniliğidir - embedding space'de generation.
    
    Args:
      - Z: random variables [batch_size, seq_len, z_dim] - uniform [0,1] noise
      - T: input time information [batch_size] - her sequence'ın uzunluğu
      
    Returns:
      - E: generated embedding [batch_size, seq_len, hidden_dim] - sentetik gizli temsil
    """        
    with tf1.variable_scope("generator", reuse = tf1.AUTO_REUSE):
      # Multi-layer RNN oluştur (diğer ağlarla aynı mimari)
      from tensorflow.python.ops import rnn_cell_impl
      cells = [rnn_cell(module_name, hidden_dim) for _ in range(num_layers)]
      e_cell = rnn_cell_impl.MultiRNNCell(cells)
      # Random noise'u RNN'den geçir
      e_outputs, e_last_states = tf1.nn.dynamic_rnn(e_cell, Z, dtype=tf.float32, sequence_length = T)
      # Hidden dimension'a project et - bu Ê (E_hat) embedding'i
      E = tf.keras.layers.Dense(hidden_dim, activation=tf.nn.sigmoid)(e_outputs)     
    return E
      
  def supervisor (H, T): 
    """Generate next sequence using the previous sequence.
    
    AÇIKLAMA: Bu ağ TimeGAN'ın EN ÖNEMLİ yeniliğidir! Temporal dynamics öğrenir.
    H_t verilen H_{t+1}'i tahmin eder. Bu supervised loss ile eğitilir ve
    zaman serilerindeki step-wise consistency'yi garanti eder.
    
    Args:
      - H: latent representation [batch_size, seq_len, hidden_dim]
      - T: input time information [batch_size] - her sequence'ın uzunluğu
      
    Returns:
      - S: generated sequence [batch_size, seq_len, hidden_dim] - bir sonraki adım tahmini
    """          
    with tf1.variable_scope("supervisor", reuse = tf1.AUTO_REUSE):
      # DİKKAT: num_layers-1 kullanılır - supervisor daha shallow
      from tensorflow.python.ops import rnn_cell_impl
      cells = [rnn_cell(module_name, hidden_dim) for _ in range(num_layers-1)]
      e_cell = rnn_cell_impl.MultiRNNCell(cells)
      # H'yi RNN'den geçir
      e_outputs, e_last_states = tf1.nn.dynamic_rnn(e_cell, H, dtype=tf.float32, sequence_length = T)
      # Bir sonraki adımın hidden state'ini tahmin et
      S = tf.keras.layers.Dense(hidden_dim, activation=tf.nn.sigmoid)(e_outputs)     
    return S
          
  def discriminator (H, T):
    """Discriminate the original and synthetic time-series data.
    
    AÇIKLAMA: Bu ağ, gizli uzayda gerçek (H) ve sentetik (Ĥ, Ê) temsilleri 
    ayırt etmeye çalışır. Klasik GAN discriminator'ından farklı olarak
    embedding space'de çalışır, raw data'da değil.
    
    Args:
      - H: latent representation [batch_size, seq_len, hidden_dim] - gerçek veya sentetik
      - T: input time information [batch_size] - her sequence'ın uzunluğu
      
    Returns:
      - Y_hat: classification results [batch_size, seq_len, 1] - gerçek/sahte skor
    """        
    with tf1.variable_scope("discriminator", reuse = tf1.AUTO_REUSE):
      # Multi-layer RNN oluştur
      from tensorflow.python.ops import rnn_cell_impl
      cells = [rnn_cell(module_name, hidden_dim) for _ in range(num_layers)]
      d_cell = rnn_cell_impl.MultiRNNCell(cells)
      # H'yi RNN'den geçir
      d_outputs, d_last_states = tf1.nn.dynamic_rnn(d_cell, H, dtype=tf.float32, sequence_length = T)
      # Binary classification için tek nöron (activation yok - logit)
      Y_hat = tf.keras.layers.Dense(1, activation=None)(d_outputs) 
    return Y_hat   
    
  # Embedder & Recovery
  # AŞAMA 1: Gerçek veriyi embedding uzayına çevir ve geri recover et
  H = embedder(X, T)                    # X → H (gerçek veri → gizli temsil)
  X_tilde = recovery(H, T)              # H → X̃ (gizli temsil → yeniden oluşturulan veri)
    
  # Generator
  # AŞAMA 2: Random noise'dan sentetik embeddings üret
  E_hat = generator(Z, T)               # Z → Ê (noise → sentetik embedding)
  H_hat = supervisor(E_hat, T)          # Ê → Ĥ (sentetik embedding → supervised embedding)
  H_hat_supervise = supervisor(H, T)    # H → S (gerçek embedding → supervised tahmini)
    
  # Synthetic data
  # AŞAMA 3: Sentetik embeddings'i gerçek veriye çevir
  X_hat = recovery(H_hat, T)            # Ĥ → X̂ (sentetik embedding → sentetik veri)
    
  # Discriminator
  # AŞAMA 4: Discriminator'a farklı inputs ver
  Y_fake = discriminator(H_hat, T)      # Ĥ'nin gerçeklik skoru (supervised synthetic)
  Y_real = discriminator(H, T)          # H'nin gerçeklik skoru (real embeddings)    
  Y_fake_e = discriminator(E_hat, T)    # Ê'nin gerçeklik skoru (raw synthetic)
    
  # Variables        
  # Her ağın parametrelerini ayrı ayrı topla - farklı loss'lar için ayrı optimizasyon
  e_vars = [v for v in tf1.trainable_variables() if v.name.startswith('embedder')]     # Embedder parametreleri
  r_vars = [v for v in tf1.trainable_variables() if v.name.startswith('recovery')]     # Recovery parametreleri
  g_vars = [v for v in tf1.trainable_variables() if v.name.startswith('generator')]    # Generator parametreleri
  s_vars = [v for v in tf1.trainable_variables() if v.name.startswith('supervisor')]   # Supervisor parametreleri
  d_vars = [v for v in tf1.trainable_variables() if v.name.startswith('discriminator')] # Discriminator parametreleri
    
  # Discriminator loss
  # AÇIKLAMA: Discriminator 3 farklı loss'u minimize eder
  D_loss_real = tf1.losses.sigmoid_cross_entropy(tf.ones_like(Y_real), Y_real)       # Gerçek H'yi 1 olarak etiketle
  D_loss_fake = tf1.losses.sigmoid_cross_entropy(tf.zeros_like(Y_fake), Y_fake)      # Sentetik Ĥ'yi 0 olarak etiketle
  D_loss_fake_e = tf1.losses.sigmoid_cross_entropy(tf.zeros_like(Y_fake_e), Y_fake_e) # Sentetik Ê'yi 0 olarak etiketle
  D_loss = D_loss_real + D_loss_fake + gamma * D_loss_fake_e                        # Toplam discriminator loss
            
  # Generator loss
  # AÇIKLAMA: Generator 4 farklı loss bileşenini minimize eder
  
  # 1. Adversarial loss - Discriminator'ı kandırmaya çalış
  G_loss_U = tf1.losses.sigmoid_cross_entropy(tf.ones_like(Y_fake), Y_fake)     # Ĥ'yi gerçek gibi göstermeye çalış
  G_loss_U_e = tf1.losses.sigmoid_cross_entropy(tf.ones_like(Y_fake_e), Y_fake_e) # Ê'yi gerçek gibi göstermeye çalış
    
  # 2. Supervised loss - TimeGAN'ın temel yeniliği!
  # H_{t+1} ile supervisor(H_t) arasındaki MSE - temporal consistency için kritik
  G_loss_S = tf1.losses.mean_squared_error(H[:,1:,:], H_hat_supervise[:,:-1,:])
    
  # 3. Moment Matching - İstatistiksel özellikler korunsun
  # Variance matching (ikinci moment)
  G_loss_V1 = tf.reduce_mean(tf.abs(tf.sqrt(tf.nn.moments(X_hat,[0])[1] + 1e-6) - tf.sqrt(tf.nn.moments(X,[0])[1] + 1e-6)))
  # Mean matching (birinci moment)  
  G_loss_V2 = tf.reduce_mean(tf.abs((tf.nn.moments(X_hat,[0])[0]) - (tf.nn.moments(X,[0])[0])))
    
  G_loss_V = G_loss_V1 + G_loss_V2  # Toplam moment matching loss
    
  # 4. Weighted Summation - Ağırlıklı toplam (λ değerleri çok önemli!)
  G_loss = G_loss_U + gamma * G_loss_U_e + 100 * tf.sqrt(G_loss_S) + 100*G_loss_V 
            
  # Embedder network loss
  # AÇIKLAMA: Embedder reconstruction loss'u - autoencoder mantığı
  E_loss_T0 = tf1.losses.mean_squared_error(X, X_tilde)  # ||X - recovery(embedder(X))||²
  E_loss0 = 10*tf.sqrt(E_loss_T0)                       # Reconstruction loss (ağırlıklı)
  E_loss = E_loss0  + 0.1*G_loss_S                      # + küçük supervised loss component
    
  # optimizer
  # AÇIKLAMA: Her ağ için ayrı optimizer - farklı eğitim aşamaları için
  E0_solver = tf1.train.AdamOptimizer().minimize(E_loss0, var_list = e_vars + r_vars)  # Sadece reconstruction
  E_solver = tf1.train.AdamOptimizer().minimize(E_loss, var_list = e_vars + r_vars)    # Reconstruction + supervised
  D_solver = tf1.train.AdamOptimizer().minimize(D_loss, var_list = d_vars)             # Discriminator loss
  G_solver = tf1.train.AdamOptimizer().minimize(G_loss, var_list = g_vars + s_vars)    # Generator + Supervisor
  GS_solver = tf1.train.AdamOptimizer().minimize(G_loss_S, var_list = g_vars + s_vars) # Sadece supervised loss   
        
  ## TimeGAN training   
  # TensorFlow session başlat ve tüm değişkenleri initialize et
  sess = tf1.Session()
  sess.run(tf1.global_variables_initializer())
    
  # ============================================================================
  # AŞAMA 1: EMBEDDING NETWORK EĞİTİMİ (Autoencoder Pretraining)
  # ============================================================================
  print('Start Embedding Network Training')
  # AÇIKLAMA: Bu aşamada sadece Embedder ve Recovery ağları eğitilir.
  # Amaç: X → H → X̃ reconstruction'ını öğrenmek. Bu, meaningful bir embedding 
  # space oluşturur ve sonraki aşamalar için sağlam bir temel sağlar.
    
  for itt in range(iterations):
    # Mini-batch oluştur
    X_mb, T_mb = batch_generator(ori_data, ori_time, batch_size)           
    # Sadece embedder ve recovery'yi eğit (reconstruction loss)        
    _, step_e_loss = sess.run([E0_solver, E_loss_T0], feed_dict={X: X_mb, T: T_mb})        
    # Her 1000 iterasyonda progress yazdır
    if itt % 1000 == 0:
      print('step: '+ str(itt) + '/' + str(iterations) + ', e_loss: ' + str(np.round(np.sqrt(step_e_loss),4)) ) 
      
  print('Finish Embedding Network Training')
    
  # ============================================================================
  # AŞAMA 2: SUPERVISED PRETRAINING
  # ============================================================================
  print('Start Training with Supervised Loss Only')
  # AÇIKLAMA: Bu aşamada Generator ve Supervisor sadece supervised loss ile eğitilir.
  # Amaç: Temporal dynamics öğrenmek. H_t → H_{t+1} mapping'ini öğrenir.
  # Adversarial eğitim başlamadan önce temporal consistency yerleştirilir.
    
  for itt in range(iterations):
    # Mini-batch oluştur
    X_mb, T_mb = batch_generator(ori_data, ori_time, batch_size)    
    # Random noise vektörü üret   
    Z_mb = random_generator(batch_size, z_dim, T_mb, max_seq_len)
    # Sadece supervised loss ile generator ve supervisor'ı eğit       
    _, step_g_loss_s = sess.run([GS_solver, G_loss_S], feed_dict={Z: Z_mb, X: X_mb, T: T_mb})       
    # Her 1000 iterasyonda progress yazdır
    if itt % 1000 == 0:
      print('step: '+ str(itt)  + '/' + str(iterations) +', s_loss: ' + str(np.round(np.sqrt(step_g_loss_s),4)) )
      
  print('Finish Training with Supervised Loss Only')
    
  # ============================================================================
  # AŞAMA 3: JOINT ADVERSARIAL TRAINING
  # ============================================================================
  print('Start Joint Training')
  # AÇIKLAMA: Bu aşamada tüm ağlar birlikte adversarial şekilde eğitilir.
  # Generator: Adversarial + Supervised + Moment matching loss
  # Discriminator: Real vs Fake classification loss
  # Embedder: Reconstruction + supervised loss
  
  for itt in range(iterations):
    # Generator training (2:1 ratio - discriminator'dan 2 kat fazla eğit)
    # AÇIKLAMA: Mode collapse'u önlemek için generator daha fazla eğitilir
    for kk in range(2):
      # Mini-batch oluştur
      X_mb, T_mb = batch_generator(ori_data, ori_time, batch_size)               
      # Random noise üret
      Z_mb = random_generator(batch_size, z_dim, T_mb, max_seq_len)
      # Generator'ı tüm loss bileşenleriyle eğit
      _, step_g_loss_u, step_g_loss_s, step_g_loss_v = sess.run([G_solver, G_loss_U, G_loss_S, G_loss_V], feed_dict={Z: Z_mb, X: X_mb, T: T_mb})
      # Embedder'ı da eğit (reconstruction + supervised)        
      _, step_e_loss_t0 = sess.run([E_solver, E_loss_T0], feed_dict={Z: Z_mb, X: X_mb, T: T_mb})   
           
    # Discriminator training        
    # Mini-batch oluştur
    X_mb, T_mb = batch_generator(ori_data, ori_time, batch_size)           
    # Random noise üret
    Z_mb = random_generator(batch_size, z_dim, T_mb, max_seq_len)
    # Discriminator loss'u kontrol et
    check_d_loss = sess.run(D_loss, feed_dict={X: X_mb, T: T_mb, Z: Z_mb})
    # AÇIKLAMA: Discriminator'ı sadece gerektiğinde eğit (over-training önlenir)
    if (check_d_loss > 0.15):        
      _, step_d_loss = sess.run([D_solver, D_loss], feed_dict={X: X_mb, T: T_mb, Z: Z_mb})
        
    # Her 1000 iterasyonda tüm loss değerlerini yazdır
    if itt % 1000 == 0:
      print('step: '+ str(itt) + '/' + str(iterations) + 
            ', d_loss: ' + str(np.round(step_d_loss,4)) + 
            ', g_loss_u: ' + str(np.round(step_g_loss_u,4)) + 
            ', g_loss_s: ' + str(np.round(np.sqrt(step_g_loss_s),4)) + 
            ', g_loss_v: ' + str(np.round(step_g_loss_v,4)) + 
            ', e_loss_t0: ' + str(np.round(np.sqrt(step_e_loss_t0),4))  )
  print('Finish Joint Training')
    
  ## Synthetic data generation
  # ============================================================================
  # SENTETIK VERİ ÜRETİMİ
  # ============================================================================
  # AÇIKLAMA: Eğitim tamamlandıktan sonra, eğitilmiş model ile sentetik veri üret
  
  # Tüm samples için random noise üret
  Z_mb = random_generator(no, z_dim, ori_time, max_seq_len)
  # Z → Ê → Ĥ → X̂ pipeline'ını çalıştır
  generated_data_curr = sess.run(X_hat, feed_dict={Z: Z_mb, X: ori_data, T: ori_time})    
    
  generated_data = list()
  
  # Her sample için gerçek uzunluğu kadar veri al (padding'i kaldır)  
  for i in range(no):
    temp = generated_data_curr[i,:ori_time[i],:]  # Sadece gerçek uzunluk kadar al
    generated_data.append(temp)
        
  # Denormalization - [0,1]'den orijinal değer aralığına geri dönüştür
  generated_data = generated_data * max_val  # Variance'ı geri getir
  generated_data = generated_data + min_val  # Mean'i geri getir
    
  return generated_data
