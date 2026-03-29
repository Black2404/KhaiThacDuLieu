from flask import Flask, render_template, request
import pandas as pd
import time
from mlxtend.frequent_patterns import apriori, fpgrowth, association_rules

app = Flask(__name__)


#  HÀM TIỀN XỬ LÝ 
def preprocess_data(df):
    df.columns = df.columns.str.strip()
    df['Invoice'] = df['Invoice'].astype(str)

    # Lọc đơn
    df = df[~df['Invoice'].str.startswith('C')]
    df = df[df['Quantity'] > 0]

    # Chuẩn hóa
    df['Description'] = df['Description'].astype(str).str.strip().str.upper()
    df.dropna(subset=['Invoice', 'Description'], inplace=True)

    # Lấy top 150 để demo 
    top_items = df['Description'].value_counts().head(150).index
    df = df[df['Description'].isin(top_items)]

    return df


def run_eclat(df_encoded, min_support):
    # df_encoded: transaction matrix, index=Invoice, columns=items, values 0/1
    n_transactions = df_encoded.shape[0]
    support_cutoff = min_support

    # Tạo tidset cho mỗi item
    item_tid = {}
    for item in df_encoded.columns:
        tid = set(df_encoded.index[df_encoded[item] == 1])
        if len(tid) / n_transactions >= support_cutoff:
            item_tid[item] = tid

    frequent_itemsets = []

    def eclat(prefix, prefix_tid, items):
        for i, (item, tidset) in enumerate(items):
            new_tid = prefix_tid & tidset if prefix_tid is not None else tidset
            support = len(new_tid) / n_transactions
            if support >= support_cutoff:
                new_itemset = prefix | {item}
                frequent_itemsets.append((frozenset(new_itemset), support))

                suffix = []
                for item2, tidset2 in items[i+1:]:
                    inter_tid = new_tid & tidset2
                    if len(inter_tid) / n_transactions >= support_cutoff:
                        suffix.append((item2, inter_tid))
                eclat(new_itemset, new_tid, suffix)

    sorted_items = sorted(item_tid.items(), key=lambda x: len(x[1]), reverse=False)
    eclat(set(), None, sorted_items)

    if not frequent_itemsets:
        return pd.DataFrame(columns=['itemsets', 'support'])

    return pd.DataFrame(frequent_itemsets, columns=['itemsets', 'support'])


@app.route("/", methods=["GET", "POST"])
def index():
    rules_table = None
    runtime = 0
    algorithm = ""
    num_rules_found = 0
    rows_before = 0  
    rows_after = 0 
    error_msg = None
    search_item = ""

    if request.method == "POST":
        try:
            #  ĐỌC FILE 
            file = request.files.get("file")
            if not file or file.filename == '':
                return render_template("index.html", error_msg="Vui lòng tải lên một tệp dữ liệu!")

            if file.filename.endswith('.csv'):
                df = pd.read_csv(file, encoding='ISO-8859-1')
            elif file.filename.endswith(('.xls', '.xlsx')):
                df = pd.read_excel(file)
            else:
                return render_template("index.html",
                                       error_msg="Định dạng file không hợp lệ. Vui lòng dùng .csv hoặc .xlsx")

            rows_before = len(df)  # Đếm số dòng dữ liệu gốc

            min_support = float(request.form.get("support", 0.02))
            min_confidence = float(request.form.get("confidence", 0.5))
            algorithm = request.form.get("algorithm", "apriori")
            search_item = request.form.get("search_item", "").strip().upper()
            one_to_one = request.form.get("one_to_one")

            df_clean = preprocess_data(df)
            rows_after = len(df_clean)  # Đếm số dòng sau khi tiền xử lý

            #  3. MA TRẬN 
            basket = (df_clean.groupby(['Invoice', 'Description'])['Quantity']
                      .sum().unstack().reset_index().fillna(0)
                      .set_index('Invoice'))
            df_encoded = (basket > 0).astype(int)

            #  4. THUẬT TOÁN 
            start_time = time.time()

            if algorithm == 'apriori':
                frequent_itemsets = apriori(df_encoded, min_support=min_support, use_colnames=True)
            elif algorithm == 'fpgrowth':
                frequent_itemsets = fpgrowth(df_encoded, min_support=min_support, use_colnames=True)
            elif algorithm == 'eclat':
                frequent_itemsets = run_eclat(df_encoded, min_support)
            else:
                # thuật toán Apriori mở rộng (sử dụng max_len để giảm lượng candidate)
                frequent_itemsets = apriori(df_encoded, min_support=min_support, use_colnames=True, max_len=3)

            if frequent_itemsets is None or frequent_itemsets.empty:
                return render_template("index.html",
                                       error_msg=f"Không tìm thấy dữ liệu phổ biến với Min Support = {min_support}. Vui lòng giảm chỉ số này xuống.")

            rules = association_rules(frequent_itemsets, metric="confidence", min_threshold=min_confidence)

            if rules.empty:
                return render_template("index.html",
                                       error_msg=f"Đã tìm thấy tập phổ biến nhưng không có luật nào đạt Min Confidence = {min_confidence}.")

            # Chuyển frozenset thành string để dễ lọc
            rules['antecedents'] = rules['antecedents'].apply(lambda x: ', '.join(list(x)))
            rules['consequents'] = rules['consequents'].apply(lambda x: ', '.join(list(x)))

            #  5. TÌM KIẾM & LỌC LUẬT 
            if search_item:
                # Xử lý nhập nhiều sản phẩm cách nhau bằng dấu phẩy
                search_keywords = '|'.join([item.strip() for item in search_item.split(',')])
                rules = rules[rules['antecedents'].str.contains(search_keywords, na=False, regex=True)]

            if one_to_one == "yes":
                # Chỉ lấy luật 1-1 (không có dấu phẩy trong cột antecedents)
                rules = rules[~rules['antecedents'].str.contains(',')]

            num_rules_found = len(rules)

            if rules.empty:
                return render_template("index.html",
                                       error_msg=f"Không có gợi ý mua kèm nào phù hợp với cấu hình/tìm kiếm hiện tại.",
                                       total_rules=0, rows_before=rows_before, rows_after=rows_after)

            # Sắp xếp các luật tốt nhất
            rules = rules.sort_values(by=['lift', 'confidence', 'support'], ascending=[False, False, False])

            # Làm tròn số liệu để hiển thị đẹp
            rules['support'] = rules['support'].round(2)
            rules['confidence'] = rules['confidence'].round(2)
            rules['lift'] = rules['lift'].round(2)

            rules_table = rules.head(50).to_dict('records')
            runtime = round(time.time() - start_time, 2)

        except Exception as e:
            return f"Lỗi không xác định: {str(e)}"

    return render_template("index.html",
                           rules=rules_table,
                           algorithm=algorithm.upper() if algorithm else "",
                           runtime=runtime,
                           total_rules=num_rules_found,
                           rows_before=rows_before,
                           rows_after=rows_after,
                           error_msg=error_msg,
                           search_item=search_item)


if __name__ == "__main__":
    app.run(debug=True)