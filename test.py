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
# 必须指向 train.py 保存模型的那个文件夹
MODEL_DIR = os.path.join(BASE_DIR, 'Validation_Results')
# 测试结果产出目录
TEST_REPORT_DIR = os.path.join(BASE_DIR, 'Final_Test_Report')
if not os.path.exists(TEST_REPORT_DIR): os.makedirs(TEST_REPORT_DIR)

# --- 2. 资源加载函数 ---
def load_test_resources():
    print("📂 正在载入测试集数据...")
    # 加载测试集
    test_df = pd.read_csv(os.path.join(DATA_DIR, 'test.txt'), sep='\t', header=None, names=['text', 'label'])
    
    # 加载标签名映射
    with open(os.path.join(DATA_DIR, 'class.txt'), 'r', encoding='utf-8') as f:
        class_map = {i: line.strip() for i, line in enumerate(f.readlines())}
    
    # 加载停用词
    stop_path = os.path.join(BASE_DIR, 'stopwords.txt')
    stopwords = set(open(stop_path, 'r', encoding='utf-8').read().split()) if os.path.exists(stop_path) else set()
    
    return test_df, class_map, stopwords

# --- 3. 核心测试逻辑 ---
def run_final_test():
    test_df, class_map, stopwords = load_test_resources()
    final_test_metrics = []

    print("\n🏁 启动测试集 (Test Set) 终极验证流程...")

    for label_id, cat_name in class_map.items():
        # A. 拼接模型路径
        model_file = os.path.join(MODEL_DIR, f"{label_id}_{cat_name}.model")
        dict_file = os.path.join(MODEL_DIR, f"{label_id}_{cat_name}.dict")
        
        # 检查文件是否存在
        if not os.path.exists(model_file) or not os.path.exists(dict_file):
            print(f"⚠️ 跳过类别 【{cat_name}】：未在 {MODEL_DIR} 中找到对应的模型或词典文件。")
            continue

        print(f"🔍 正在加载并测试类别: 【{cat_name}】")

        # B. 加载模型和词典
        # 这一步非常关键：必须用训练时的词典来处理测试集的新闻
        lda = LdaModel.load(model_file)
        dictionary = corpora.Dictionary.load(dict_file)

        # C. 准备测试数据 (抽样 500 条进行快速准确测试)
        sub_test = test_df[test_df['label'] == label_id].head(500)
        
        # 预处理：分词 -> 过滤停用词 -> 词袋化
        test_corpus = [
            dictionary.doc2bow([w for w in jieba.lcut(str(t)) if len(w) > 1 and w not in stopwords]) 
            for t in sub_test['text']
        ]
        
        # D. 计算该类别在测试集上的最终困惑度
        test_score = lda.log_perplexity(test_corpus)
        final_test_metrics.append({
            'Category': cat_name,
            'Test_Score': test_score
        })
        print(f"📊 测试得分: {test_score:.2f}")

    # --- 4. 生成最终“高考”成绩图 ---
    if final_test_metrics:
        plot_final_test_report(final_test_metrics)
    else:
        print("❌ 错误：没有任何测试结果生成，请检查模型文件路径。")

def plot_final_test_report(metrics):
    df_test = pd.DataFrame(metrics)
    plt.figure(figsize=(12, 6))
    
    # 绘制深绿色的柱状图，象征通过测试
    plt.bar(df_test['Category'], df_test['Test_Score'], color='#2D8C4D', alpha=0.8)
    
    plt.title('LDA模型在 13 个新闻频道测试集上的最终得分', fontsize=15)
    plt.ylabel('对数困惑度 (Log Perplexity)', fontsize=12)
    plt.xlabel('新闻频道', fontsize=12)
    plt.xticks(rotation=45)
    plt.grid(axis='y', linestyle=':', alpha=0.7)
    
    save_path = os.path.join(TEST_REPORT_DIR, 'final_test_score.png')
    plt.savefig(save_path)
    print(f"\n🏆 终极测试图表已保存至: {save_path}")

if __name__ == "__main__":
    run_final_test()