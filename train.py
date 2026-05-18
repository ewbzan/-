import pandas as pd
import jieba
import os
import matplotlib.pyplot as plt
from gensim import corpora
from gensim.models import LdaModel

# --- 1. 环境初始化 ---
plt.rcParams['font.sans-serif'] = ['SimHei'] 
plt.rcParams['axes.unicode_minus'] = False

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'TouTIaoNews')
# 这里是保存成果（图表、模型文件）的总目录
SAVE_DIR = os.path.join(BASE_DIR, 'Validation_Results')
if not os.path.exists(SAVE_DIR): os.makedirs(SAVE_DIR)

# --- 2. 资源加载与预处理 ---
def load_and_preprocess():
    print("📂 正在载入数据资源...")
    train_df = pd.read_csv(os.path.join(DATA_DIR, 'train.txt'), sep='\t', header=None, names=['text', 'label'])
    dev_df = pd.read_csv(os.path.join(DATA_DIR, 'dev.txt'), sep='\t', header=None, names=['text', 'label'])
    
    with open(os.path.join(DATA_DIR, 'class.txt'), 'r', encoding='utf-8') as f:
        class_map = {i: line.strip() for i, line in enumerate(f.readlines())}
    
    stop_path = os.path.join(BASE_DIR, 'stopwords.txt')
    stopwords = set(open(stop_path, 'r', encoding='utf-8').read().split()) if os.path.exists(stop_path) else set()
    
    return train_df, dev_df, class_map, stopwords

def clean_text(text, stopwords):
    return [w for w in jieba.lcut(str(text)) if len(w) > 1 and w not in stopwords]

# --- 3. 核心执行逻辑 ---
def run_pipeline():
    train_df, dev_df, class_map, stopwords = load_and_preprocess()
    all_metrics = [] 
    BATCH_STEP = 3 

    for i, (label_id, cat_name) in enumerate(class_map.items()):
        print(f"\n🛠️  正在处理第 {i+1}/13 类: 【{cat_name}】")
        
        # --- A. 训练阶段 (基于 Train) ---
        t_sub = train_df[train_df['label'] == label_id].head(1000)
        t_texts = [clean_text(t, stopwords) for t in t_sub['text']]
        
        dictionary = corpora.Dictionary(t_texts)
        t_corpus = [dictionary.doc2bow(text) for text in t_texts]
        
        # 训练 LDA 模型
        lda = LdaModel(corpus=t_corpus, id2word=dictionary, num_topics=3, passes=10)
        
        # --- 【重点：保存模型与词典到硬盘】 ---
        # 每一个类别都会生成一对文件：.model 和 .dict
        model_name = f"{label_id}_{cat_name}.model"
        dict_name = f"{label_id}_{cat_name}.dict"
        
        lda.save(os.path.join(SAVE_DIR, model_name))
        dictionary.save(os.path.join(SAVE_DIR, dict_name))
        print(f"💾 模型存档成功: {model_name}")

        # --- B. 验证阶段 (基于 Dev) ---
        d_sub = dev_df[dev_df['label'] == label_id].head(200)
        d_texts = [clean_text(t, stopwords) for t in d_sub['text']]
        d_corpus = [dictionary.doc2bow(text) for text in d_texts]
        
        # 计算当前类的困惑度指标
        train_perp = lda.log_perplexity(t_corpus)
        dev_perp = lda.log_perplexity(d_corpus)
        
        all_metrics.append({
            'Category': cat_name,
            'Train_Score': train_perp,
            'Dev_Score': dev_perp
        })

        # --- C. 阶段性报告 ---
        if (i + 1) % BATCH_STEP == 0 or (i + 1) == len(class_map):
            recent_dev = [m['Dev_Score'] for m in all_metrics[-BATCH_STEP:]]
            avg_dev = sum(recent_dev) / len(recent_dev)
            print(f"📢 [阶段报告] 当前平均验证困惑度: {avg_dev:.2f}")

    # --- 4. 生成可视化全量检测图 ---
    plot_fitting_report(all_metrics)

def plot_fitting_report(metrics):
    df_plot = pd.DataFrame(metrics)
    plt.figure(figsize=(14, 7))
    plt.plot(df_plot['Category'], df_plot['Train_Score'], marker='o', color='#1f77b4', label='训练集拟合度')
    plt.plot(df_plot['Category'], df_plot['Dev_Score'], marker='s', ls='--', color='#d62728', label='验证集泛化度')
    plt.title('13个新闻类别模型拟合程度全量检测图', fontsize=15)
    plt.xticks(rotation=45)
    plt.legend()
    plt.tight_layout()
    
    save_path = os.path.join(SAVE_DIR, 'full_fitting_analysis.png')
    plt.savefig(save_path)
    print(f"\n📈 可视化图表已生成: {save_path}")

if __name__ == "__main__":
    run_pipeline()