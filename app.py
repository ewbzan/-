import jieba
import os
from gensim import corpora
from gensim.models import LdaModel

# --- 1. 环境与路径配置 ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'TouTIaoNews')
MODEL_DIR = os.path.join(BASE_DIR, 'Validation_Results')

# 加载类别映射和停用词
with open(os.path.join(DATA_DIR, 'class.txt'), 'r', encoding='utf-8') as f:
    class_map = {i: line.strip() for i, line in enumerate(f.readlines())}

stop_path = os.path.join(BASE_DIR, 'stopwords.txt')
stopwords = set(open(stop_path, 'r', encoding='utf-8').read().split()) if os.path.exists(stop_path) else set()

# --- 2. 加载全量专家模型 ---
def load_all_experts():
    experts = {}
    print("🧠 正在唤醒 13 个领域的专家模型...")
    for label_id, cat_name in class_map.items():
        model_file = os.path.join(MODEL_DIR, f"{label_id}_{cat_name}.model")
        dict_file = os.path.join(MODEL_DIR, f"{label_id}_{cat_name}.dict")
        
        if os.path.exists(model_file):
            lda = LdaModel.load(model_file)
            dictionary = corpora.Dictionary.load(dict_file)
            experts[cat_name] = (lda, dictionary)
    return experts

# --- 3. 核心预测函数 ---
def predict_topic(text, experts):
    # 预处理输入文本
    words = [w for w in jieba.lcut(text) if len(w) > 1 and w not in stopwords]
    if not words:
        return "文本太短或无有效词汇，无法判断。"

    best_cat = None
    max_score = float('-inf')

    # 让 13 个专家逐一审阅
    for cat_name, (lda, dictionary) in experts.items():
        # 将输入文本转为该专家熟悉的词袋格式
        bow = dictionary.doc2bow(words)
        if not bow: continue
        
        # 计算该模型对这段文字的“认可度”（对数似然度）
        # 这里用 score 方法，数值越大（越接近 0）表示越契合
        score = lda.log_perplexity([bow])
        
        if score > max_score:
            max_score = score
            best_cat = cat_name

    return best_cat, max_score

# --- 4. 交互界面 ---
if __name__ == "__main__":
    all_experts = load_all_experts()
    print("\n✨ 模型泛化引擎已就绪！")
    print("---------------------------------------")
    
    while True:
        user_input = input("\n请输入一段新闻描述（输入 q 退出）: ")
        if user_input.lower() == 'q':
            break
        
        category, score = predict_topic(user_input, all_experts)
        print(f"🔮 预测主题: 【{category}】")
        print(f"📊 置信度参考: {score:.2f}")