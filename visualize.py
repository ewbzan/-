import os
import pandas as pd
import jieba
from gensim import corpora
from gensim.models import LdaModel
import pyLDAvis.gensim_models

# --- 1. 配置路径 ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'TouTIaoNews')
MODEL_DIR = os.path.join(BASE_DIR, 'Validation_Results')
VIS_DIR = os.path.join(BASE_DIR, 'Topic_Visualization')

if not os.path.exists(VIS_DIR): os.makedirs(VIS_DIR)

# --- 2. 辅助函数：加载数据和分词 ---
def load_resources():
    train_df = pd.read_csv(os.path.join(DATA_DIR, 'train.txt'), sep='\t', header=None, names=['text', 'label'])
    with open(os.path.join(DATA_DIR, 'class.txt'), 'r', encoding='utf-8') as f:
        class_map = {i: line.strip() for i, line in enumerate(f.readlines())}
    stop_path = os.path.join(BASE_DIR, 'stopwords.txt')
    stopwords = set(open(stop_path, 'r', encoding='utf-8').read().split()) if os.path.exists(stop_path) else set()
    return train_df, class_map, stopwords

# --- 3. 核心可视化生成逻辑 ---
def generate_visualizations():
    train_df, class_map, stopwords = load_resources()
    print("🎨 开始修复并生成 LDA 交互式可视化...")

    for label_id, cat_name in class_map.items():
        model_file = os.path.join(MODEL_DIR, f"{label_id}_{cat_name}.model")
        dict_file = os.path.join(MODEL_DIR, f"{label_id}_{cat_name}.dict")
        
        if not os.path.exists(model_file): continue
        print(f"⌛ 正在绘制: {cat_name} ...")

        try:
            # A. 加载模型和词典
            lda = LdaModel.load(model_file)
            dictionary = corpora.Dictionary.load(dict_file)

            # B. 【关键修复】从训练集中抽取该类别的样本作为可视化底数
            # 抽取 500 条即可，太多了生成 HTML 会很慢
            sub_df = train_df[train_df['label'] == label_id].head(500)
            texts = [[w for w in jieba.lcut(str(t)) if len(w)>1 and w not in stopwords] for t in sub_df['text']]
            corpus = [dictionary.doc2bow(text) for text in texts]

            # C. 准备可视化数据 (现在传入了真正的 corpus)
            vis_data = pyLDAvis.gensim_models.prepare(lda, corpus, dictionary)
            
            # D. 保存 HTML
            save_path = os.path.join(VIS_DIR, f"{label_id}_{cat_name}_vis.html")
            pyLDAvis.save_html(vis_data, save_path)
            print(f"✅ 成功生成: {save_path}")

        except Exception as e:
            print(f"❌ {cat_name} 绘制失败，原因: {e}")

if __name__ == "__main__":
    generate_visualizations()