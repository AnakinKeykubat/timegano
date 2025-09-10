"""Time-series Generative Adversarial Networks (TimeGAN) Codebase.

Reference: Jinsung Yoon, Daniel Jarrett, Mihaela van der Schaar, 
"Time-series Generative Adversarial Networks," 
Neural Information Processing Systems (NeurIPS), 2019.

Paper link: https://papers.nips.cc/paper/8789-time-series-generative-adversarial-networks

Last updated Date: April 24th 2020
Code author: Jinsung Yoon (jsyoon0823@gmail.com)

-----------------------------

predictive_metrics.py

Note: Use post-hoc RNN to classify original data and synthetic data

Output: discriminative score (np.abs(classification accuracy - 0.5))
"""

# Necessary Packages
import tensorflow as tf
import numpy as np
import tensorflow.compat.v1 as tf1
from sklearn.metrics import accuracy_score
from utils import train_test_divide, extract_time, batch_generator


def discriminative_score_metrics (ori_data, generated_data):
  """Use post-hoc RNN to classify original data and synthetic data
  
  AÇIKLAMA: Bu metrik TimeGAN'ın distributional similarity'sini ölçer.
  Post-hoc bir RNN classifier eğitilir ve gerçek/sentetik veriyi ayırt etmeye çalışır.
  İdeal sonuç: Classifier'ın accuracy'si 0.5'e yakın olmalı (random guess).
  Bu, sentetik verinin gerçek veri dağılımını başarıyla taklit ettiğini gösterir.
  
  Skor hesaplama: |0.5 - accuracy| 
  - 0.0'a yakın = İyi (classifier ayırt edemiyor)
  - 0.5'e yakın = Kötü (classifier kolayca ayırt ediyor)
  
  Args:
    - ori_data: original data [list] - gerçek zaman serisi verileri
    - generated_data: generated synthetic data [list] - sentetik zaman serisi verileri
    
  Returns:
    - discriminative_score: np.abs(classification accuracy - 0.5) - discriminative skor
  """
  # Initialization on the Graph
  # TensorFlow grafiğini temizle
  tf1.reset_default_graph()

  # Basic Parameters
  # Veri boyutlarını çıkar
  no, seq_len, dim = np.asarray(ori_data).shape    
    
  # Set maximum sequence length and each sequence length
  # Her iki veri seti için de zaman bilgilerini çıkar
  ori_time, ori_max_seq_len = extract_time(ori_data)
  generated_time, generated_max_seq_len = extract_time(ori_data)  # BUG: generated_data olmalı
  max_seq_len = max([ori_max_seq_len, generated_max_seq_len])  
     
  ## Build a post-hoc RNN discriminator network 
  # AÇIKLAMA: TimeGAN'dan bağımsız, sadece classification için yeni bir RNN
  # Network parameters
  hidden_dim = int(dim/2)  # Feature sayısının yarısı kadar hidden unit
  iterations = 2000        # Classifier için yeterli eğitim
  batch_size = 128         # Standard batch size
    
  # Input place holders
  # AÇIKLAMA: Classifier'a hem gerçek hem sentetik veri verilecek
  X = tf1.placeholder(tf.float32, [None, max_seq_len, dim], name = "myinput_x")        # Gerçek veri
  X_hat = tf1.placeholder(tf.float32, [None, max_seq_len, dim], name = "myinput_x_hat") # Sentetik veri
    
  T = tf1.placeholder(tf.int32, [None], name = "myinput_t")        # Gerçek veri uzunlukları
  T_hat = tf1.placeholder(tf.int32, [None], name = "myinput_t_hat") # Sentetik veri uzunlukları
    
  # discriminator function
  def discriminator (x, t):
    """Simple discriminator function.
    
    Args:
      - x: time-series data
      - t: time information
      
    Returns:
      - y_hat_logit: logits of the discriminator output
      - y_hat: discriminator output
      - d_vars: discriminator variables
    """
    with tf1.variable_scope("discriminator", reuse = tf1.AUTO_REUSE) as vs:
      from tensorflow.python.ops import rnn_cell_impl
      d_cell = rnn_cell_impl.GRUCell(num_units=hidden_dim, activation=tf.nn.tanh, name = 'd_cell')
      d_outputs, d_last_states = tf1.nn.dynamic_rnn(d_cell, x, dtype=tf.float32, sequence_length = t)
      y_hat_logit = tf.keras.layers.Dense(1, activation=None)(d_last_states) 
      y_hat = tf.nn.sigmoid(y_hat_logit)
      d_vars = [v for v in tf1.trainable_variables() if v.name.startswith(vs.name)]
    
    return y_hat_logit, y_hat, d_vars
    
  y_logit_real, y_pred_real, d_vars = discriminator(X, T)
  y_logit_fake, y_pred_fake, _ = discriminator(X_hat, T_hat)
        
  # Loss for the discriminator
  d_loss_real = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(logits = y_logit_real, 
                                                                       labels = tf.ones_like(y_logit_real)))
  d_loss_fake = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(logits = y_logit_fake, 
                                                                       labels = tf.zeros_like(y_logit_fake)))
  d_loss = d_loss_real + d_loss_fake
    
  # optimizer
  d_solver = tf1.train.AdamOptimizer().minimize(d_loss, var_list = d_vars)
        
  ## Train the discriminator   
  # Start session and initialize
  sess = tf1.Session()
  sess.run(tf1.global_variables_initializer())
    
  # Train/test division for both original and generated data
  train_x, train_x_hat, test_x, test_x_hat, train_t, train_t_hat, test_t, test_t_hat = \
  train_test_divide(ori_data, generated_data, ori_time, generated_time)
    
  # Training step
  for itt in range(iterations):
          
    # Batch setting
    X_mb, T_mb = batch_generator(train_x, train_t, batch_size)
    X_hat_mb, T_hat_mb = batch_generator(train_x_hat, train_t_hat, batch_size)
          
    # Train discriminator
    _, step_d_loss = sess.run([d_solver, d_loss], 
                              feed_dict={X: X_mb, T: T_mb, X_hat: X_hat_mb, T_hat: T_hat_mb})            
    
  ## Test the performance on the testing set    
  y_pred_real_curr, y_pred_fake_curr = sess.run([y_pred_real, y_pred_fake], 
                                                feed_dict={X: test_x, T: test_t, X_hat: test_x_hat, T_hat: test_t_hat})
    
  y_pred_final = np.squeeze(np.concatenate((y_pred_real_curr, y_pred_fake_curr), axis = 0))
  y_label_final = np.concatenate((np.ones([len(y_pred_real_curr),]), np.zeros([len(y_pred_fake_curr),])), axis = 0)
    
  # Compute the accuracy
  acc = accuracy_score(y_label_final, (y_pred_final>0.5))
  discriminative_score = np.abs(0.5-acc)
    
  return discriminative_score  
