import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from scipy import stats
import nltk
from nltk.corpus import stopwords
from collections import Counter
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor
from io import BytesIO

# ===== Inisialisasi NLTK =====
@st.cache_data
def init_nltk():
    nltk.download('stopwords', quiet=True)
    return set(stopwords.words('english'))

EN_STOPWORDS = init_nltk()

# ===== CSS PERFECT MAIN CARD =====
def load_css(dark_mode):
    if dark_mode:
        bg = 'linear-gradient(135deg, #0a3d0a, #0f801f)'
        card_bg = '#163e16'
        text_color = 'white'
        shadow = '0 8px 32px rgba(0,0,0,0.4)'
    else:
        bg = 'linear-gradient(135deg, #a8d5a8, #4caf50)'
        card_bg = 'linear-gradient(145deg, #f6fff6, #e8f5e8)'
        text_color = '#2d2d2d'
        shadow = '0 8px 32px rgba(0,0,0,0.15)'
    
    css = f"""
    <style>
    body {{ background: {bg}; color: {text_color}; }}
    .main-card {{
        background: {card_bg};
        border-radius: 20px;
        padding: 2rem;
        box-shadow: {shadow};
        border: 1px solid rgba(255,255,255,0.2);
        margin: 1rem 0;
    }}
    .stats-card {{
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white !important;
        border-radius: 15px;
        padding: 1.5rem;
        box-shadow: {shadow};
        margin: 1rem 0;
    }}
    .metric-card {{
        background: rgba(255,255,255,0.95);
        border-radius: 12px;
        padding: 1.5rem;
        text-align: center;
        box-shadow: 0 4px 20px rgba(0,0,0,0.1);
        border-left: 4px solid #4caf50;
        margin: 1rem 0;
    }}
    .stButton > button {{
        background: linear-gradient(45deg, #4caf50, #45a049);
        color: white;
        border-radius: 25px;
        border: none;
        padding: 0.75rem 2rem;
        font-weight: bold;
        box-shadow: 0 4px 15px rgba(76,175,80,0.4);
        width: 100%;
    }}
    .stButton > button:hover {{
        background: linear-gradient(45deg, #45a049, #4caf50);
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(76,175,80,0.6);
    }}
    .block-container {{ padding-top: 2rem; }}
    h1, h2, h3 {{ color: {text_color} !important; }}
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)

# ===== KAMUS MULTIBAHASA LENGKAP 6 BAHASA =====
TEXTS = {
    'EN': {
        'title': '📊 Survey Data Analyzer Pro', 'subtitle': 'Advanced analytics with beautiful cards',
        'upload_label': '📁 Upload CSV/XLS/XLSX', 'language': '🌐 Language', 'dark_mode': '🌙 Dark Mode',
        'filter_label': '🔍 Filter Data', 'select_column': 'Select column', 'select_values': 'Select values',
        'tab_descriptive': '📈 Descriptive Stats', 'tab_visual': '📊 Visualizations', 
        'tab_corr': '🔗 Correlations', 'tab_text': '📝 Text Analysis', 'export_pdf': '📄 Export PDF',
        'no_file': 'Please upload a file to start analysis.', 'upload_error': 'Failed to load file.',
        'preview_title': 'Data Preview', 'rows': 'Rows', 'columns': 'Columns',
        'num_numeric': 'Numeric Cols', 'num_non_numeric': 'Other Cols',
        'select_num_col': 'Select numeric column', 'select_num_col_2': 'Select 2nd numeric column',
        'select_cat_col': 'Select categorical column', 'descriptive_stats': 'Statistics',
        'freq_table': 'Frequency Table', 'select_text_col': 'Select text column',
        'download_ready': 'Report ready for download'
    },
    'ID': {
        'title': '📊 Analisis Data Survei Pro', 'subtitle': 'Analitik canggih dengan kartu cantik',
        'upload_label': '📁 Unggah CSV/XLS/XLSX', 'language': '🌐 Bahasa', 'dark_mode': '🌙 Mode Gelap',
        'filter_label': '🔍 Filter Data', 'select_column': 'Pilih kolom', 'select_values': 'Pilih nilai',
        'tab_descriptive': '📈 Statistik Deskriptif', 'tab_visual': '📊 Visualisasi', 
        'tab_corr': '🔗 Korelasi', 'tab_text': '📝 Analisis Teks', 'export_pdf': '📄 Ekspor PDF',
        'no_file': 'Unggah file untuk memulai analisis.', 'upload_error': 'Gagal memuat file.',
        'preview_title': 'Pratinjau Data', 'rows': 'Baris', 'columns': 'Kolom',
        'num_numeric': 'Kolom Numerik', 'num_non_numeric': 'Kolom Lain',
        'select_num_col': 'Pilih kolom numerik', 'select_num_col_2': 'Pilih kolom numerik kedua',
        'select_cat_col': 'Pilih kolom kategorik', 'descriptive_stats': 'Statistik',
        'freq_table': 'Tabel Frekuensi', 'select_text_col': 'Pilih kolom teks',
        'download_ready': 'Laporan siap diunduh'
    },
    'JP': {
        'title': '📊 調査データアナライザー Pro', 'subtitle': '美しいカードで高度な分析',
        'upload_label': '📁 CSV/XLS/XLSXをアップロード', 'language': '🌐 言語', 'dark_mode': '🌙 ダークモード',
        'filter_label': '🔍 データフィルター', 'select_column': '列を選択', 'select_values': '値を選択',
        'tab_descriptive': '📈 記述統計', 'tab_visual': '📊 可視化', 
        'tab_corr': '🔗 相関分析', 'tab_text': '📝 テキスト分析', 'export_pdf': '📄 PDF出力',
        'no_file': '分析を開始するにはファイルをアップロードしてください。', 'upload_error': 'ファイル読み込みエラー。',
        'preview_title': 'データプレビュー', 'rows': '行数', 'columns': '列数',
        'num_numeric': '数値列', 'num_non_numeric': 'その他列',
        'select_num_col': '数値列を選択', 'select_num_col_2': '2番目の数値列を選択',
        'select_cat_col': 'カテゴリ列を選択', 'descriptive_stats': '統計量',
        'freq_table': '頻度表', 'select_text_col': 'テキスト列を選択',
        'download_ready': 'レポートのダウンロード準備完了'
    },
    'KR': {
        'title': '📊 설문조사 데이터 분석기 Pro', 'subtitle': '아름다운 카드로 고급 분석',
        'upload_label': '📁 CSV/XLS/XLSX 업로드', 'language': '🌐 언어', 'dark_mode': '🌙 다크 모드',
        'filter_label': '🔍 데이터 필터', 'select_column': '열 선택', 'select_values': '값 선택',
        'tab_descriptive': '📈 기술통계', 'tab_visual': '📊 시각화', 
        'tab_corr': '🔗 상관분석', 'tab_text': '📝 텍스트 분석', 'export_pdf': '📄 PDF 내보내기',
        'no_file': '분석을 시작하려면 파일을 업로드하세요.', 'upload_error': '파일 로드 실패.',
        'preview_title': '데이터 미리보기', 'rows': '행 수', 'columns': '열 수',
        'num_numeric': '수치형 열', 'num_non_numeric': '기타 열',
        'select_num_col': '수치형 열 선택', 'select_num_col_2': '두 번째 수치형 열 선택',
        'select_cat_col': '범주형 열 선택', 'descriptive_stats': '통계량',
        'freq_table': '빈도표', 'select_text_col': '텍스트 열 선택',
        'download_ready': '보고서 다운로드 준비 완료'
    },
    'CN': {
        'title': '📊 调查数据分析器 Pro', 'subtitle': '使用精美卡片进行高级分析',
        'upload_label': '📁 上传CSV/XLS/XLSX', 'language': '🌐 语言', 'dark_mode': '🌙 深色模式',
        'filter_label': '🔍 数据过滤', 'select_column': '选择列', 'select_values': '选择值',
        'tab_descriptive': '📈 描述性统计', 'tab_visual': '📊 可视化', 
        'tab_corr': '🔗 相关性分析', 'tab_text': '📝 文本分析', 'export_pdf': '📄 导出PDF',
        'no_file': '请上传文件开始分析。', 'upload_error': '文件加载失败。',
        'preview_title': '数据预览', 'rows': '行数', 'columns': '列数',
        'num_numeric': '数值列', 'num_non_numeric': '其他列',
        'select_num_col': '选择数值列', 'select_num_col_2': '选择第二个数值列',
        'select_cat_col': '选择分类列', 'descriptive_stats': '统计量',
        'freq_table': '频数表', 'select_text_col': '选择文本列',
        'download_ready': '报告已准备好下载'
    },
    'AR': {
        'title': '📊 محلل بيانات الاستطلاع Pro', 'subtitle': 'تحليلات متقدمة ببطاقات جميلة',
        'upload_label': '📁 رفع CSV/XLS/XLSX', 'language': '🌐 اللغة', 'dark_mode': '🌙 الوضع المظلم',
        'filter_label': '🔍 تصفية البيانات', 'select_column': 'اختر العمود', 'select_values': 'اختر القيم',
        'tab_descriptive': '📈 الإحصاءات الوصفية', 'tab_visual': '📊 التصورات', 
        'tab_corr': '🔗 تحليل الارتباط', 'tab_text': '📝 تحليل النصوص', 'export_pdf': '📄 تصدير PDF',
        'no_file': 'يرجى رفع ملف لبدء التحليل.', 'upload_error': 'فشل تحميل الملف.',
        'preview_title': 'معاينة البيانات', 'rows': 'عدد الصفوف', 'columns': 'عدد الأعمدة',
        'num_numeric': 'الأعمدة الرقمية', 'num_non_numeric': 'الأعمدة الأخرى',
        'select_num_col': 'اختر العمود الرقمي', 'select_num_col_2': 'اختر العمود الرقمي الثاني',
        'select_cat_col': 'اختر العمود الفئوي', 'descriptive_stats': 'الإحصاءات',
        'freq_table': 'جدول الترددات', 'select_text_col': 'اختر عمود النص',
        'download_ready': 'التقرير جاهز للتنزيل'
    }
}

# ===== HELPER FUNCTIONS =====
@st.cache_data
def load_data(uploaded_file):
    try:
        if uploaded_file.name.endswith('.csv'):
            return pd.read_csv(uploaded_file)
        elif uploaded_file.name.endswith(('.xls', '.xlsx')):
            return pd.read_excel(uploaded_file)
    except:
        return None
    return None

def preprocess_text_series(series):
    series = series.dropna().astype(str).str.lower()
    series = series.str.replace(r'[^\w\s]', ' ', regex=True)
    tokens = series.str.split()
    return [token for sublist in tokens for token in sublist 
            if token not in EN_STOPWORDS and token.isalpha()]

def get_stats_table(df):
    numeric_cols = df.select_dtypes(include=np.number).columns
    stats_data = []
    for col in numeric_cols:
        s = df[col].dropna()
        if len(s) > 0:
            mode_val = s.mode().iloc[0] if not s.mode().empty else np.nan
            stats_data.append({
                'Column': col, 'N': len(s), 'Mean': f"{s.mean():.3f}",
                'Median': f"{s.median():.3f}", 'Mode': f"{mode_val:.3f}" if not np.isnan(mode_val) else 'N/A',
                'Min': f"{s.min():.3f}", 'Max': f"{s.max():.3f}", 
                'Std': f"{s.std():.3f}", 'Range': f"{s.max()-s.min():.3f}"
            })
    return pd.DataFrame(stats_data)

def frequency_tables(df, col):
    vc = df[col].value_counts(dropna=False)
    total = len(df[col])
    return pd.DataFrame({'Count': vc, 'Percent': (100 * vc / total).round(2)})

def visualize_data(df, num_col=None, num_col2=None, cat_col=None):
    plt.style.use('default')
    plt.figure(figsize=(8, 5))
    
    if num_col and num_col2:
        plt.subplot(1, 1, 1)
        sns.scatterplot(data=df, x=num_col, y=num_col2, color='green', alpha=0.6)
        sns.regplot(data=df, x=num_col, y=num_col2, scatter=False, color='darkgreen')
        plt.title(f'{num_col} vs {num_col2}')
    elif num_col:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
        sns.histplot(df[num_col].dropna(), kde=True, ax=ax1, color='green')
        ax1.set_title(f'Histogram: {num_col}')
        sns.boxplot(y=df[num_col].dropna(), ax=ax2, color='mediumseagreen')
        ax2.set_title(f'Boxplot: {num_col}')
        plt.tight_layout()
        plt.close('all')
        return fig
    elif cat_col:
        top_n = df[cat_col].value_counts().head(15)
        plt.figure(figsize=(8, 6))
        sns.barplot(x=top_n.values, y=top_n.index, palette="Greens_d")
        plt.title(f'Top 15: {cat_col}')
    
    plt.tight_layout()
    return plt.gcf()

def correlation_analysis(df, col1, col2):
    x, y = df[col1].dropna(), df[col2].dropna()
    valid_idx = x.index.intersection(y.index)
    if len(valid_idx) < 3: return None
    
    x, y = x.loc[valid_idx], y.loc[valid_idx]
    pearson = stats.pearsonr(x, y)
    spearman = stats.spearmanr(x, y)
    
    def interpret(r): 
        r_abs = abs(r)
        return 'No corr' if r_abs < 0.1 else 'Weak' if r_abs < 0.4 else 'Moderate' if r_abs < 0.7 else 'Strong'
    
    return {
        'pearson': (pearson[0], pearson[1], interpret(pearson[0])),
        'spearman': (spearman[0], spearman[1], interpret(spearman[0]))
    }

# ===== UPGRADED PDF GENERATOR - FULL DATA EXPORT =====
# ===== FIXED PDF GENERATOR - COMPLETE & WORKING =====
def build_pdf_report(df, texts):
    from reportlab.lib.utils import ImageReader
    import io
    import matplotlib
    matplotlib.use('Agg')  # Non-GUI backend
    
    buffer = BytesIO()
    c = canvas.Canvas(buffer, pagesize=letter)
    width, height = letter
    y = height - 60
    margin = 60
    
    def write_line(text, font_size=12, bold=False, color=HexColor('#000000'), x=margin):
        nonlocal y
        if bold:
            c.setFont("Helvetica-Bold", font_size)
        else:
            c.setFont("Helvetica", font_size)
        c.setFillColor(color)
        c.drawString(x, y, text)
        y -= 18
        if y < 100:  # FIXED: Single page break condition
            c.showPage()
            y = height - 60
    
    def add_chart_to_pdf(fig, title, current_y):
        nonlocal y
        img_buffer = io.BytesIO()
        fig.savefig(img_buffer, format='png', dpi=100, bbox_inches='tight', facecolor='white')
        img_buffer.seek(0)
        img = ImageReader(img_buffer)
        
        img_width, img_height = 400, 250
        
        # Page break if needed
        if current_y - img_height < 120:
            c.showPage()
            y = height - 60
        
        c.drawImage(img, margin, y - img_height, width=img_width, height=img_height)
        y = y - img_height - 10
        write_line(title, 11, bold=True)
        y -= 25  # Space after chart
        plt.close(fig)
    
    # HEADER
    c.setFont("Helvetica-Bold", 20)
    c.setFillColor(HexColor('#6B7A8F'))
    c.drawString(margin, y, texts['title'])
    y -= 50
    
    c.setFont("Helvetica", 12)
    c.drawString(margin, y, f"📊 Rows: {df.shape[0]} | Columns: {df.shape[1]}")
    c.drawString(margin, y-15, f"Generated: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')}")
    y -= 50
    
    # 1. DESCRIPTIVE STATISTICS (Mean, Median, Mode, Min, Max, Std)
    stats_df = get_stats_table(df)
    if not stats_df.empty:
        write_line("📈 DESCRIPTIVE STATISTICS", 14, bold=True, color=HexColor('#2E7D32'))
        write_line("Complete Statistics:", 12, bold=True)
        
        for _, row in stats_df.iterrows():
            line1 = f"  {row['Column']}:"
            line2 = f"    Mean={row['Mean']} | Median={row['Median']} | Mode={row['Mode']}"
            line3 = f"    Min={row['Min']} | Max={row['Max']} | Std={row['Std']} | N={row['N']}"
            write_line(line1, 10, bold=True)
            write_line(line2, 9)
            write_line(line3, 9)
    
    # 2. HISTOGRAMS & BOXPLOUTS (Top 3 numeric columns)
    numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
    if numeric_cols:
        write_line("📊 VISUAL DISTRIBUTIONS", 14, bold=True, color=HexColor('#1976D2'))
        
        for col in numeric_cols[:3]:
            try:
                fig = visualize_data(df, num_col=col)
                add_chart_to_pdf(fig, f"Histogram & Boxplot: {col}", y)
            except:
                write_line(f"  Chart unavailable for: {col}", 10)
    
    # 3. FREQUENCY TABLES (Top 3 categorical)
    cat_cols = df.select_dtypes(include=['object']).columns.tolist()
    if cat_cols:
        write_line("📋 FREQUENCY & PERCENTAGE TABLES", 14, bold=True, color=HexColor('#F57C00'))
        for col in cat_cols[:3]:
            write_line(f"{col} (Top 10):", 12, bold=True)
            top10 = df[col].value_counts().head(10)
            for val, count in top10.items():
                pct = count / len(df) * 100
                val_short = str(val)[:25]
                write_line(f"  {val_short}: {count} ({pct:.1f}%)", 9)
    
    # 4. CORRELATIONS (Top 2 scatter plots)
    if len(numeric_cols) >= 2:
        write_line("🔗 CORRELATION ANALYSIS", 14, bold=True, color=HexColor('#C2185B'))
        corr_pairs = []
        for i in range(min(3, len(numeric_cols))):
            for j in range(i+1, min(i+4, len(numeric_cols))):
                result = correlation_analysis(df, numeric_cols[i], numeric_cols[j])
                if result:
                    pearson_r = result['pearson'][0]
                    corr_pairs.append((numeric_cols[i], numeric_cols[j], pearson_r))
        
        corr_pairs.sort(key=lambda x: abs(x[2]), reverse=True)
        for col1, col2, r in corr_pairs[:2]:
            try:
                fig = visualize_data(df, num_col=col1, num_col2=col2)
                direction = "Positive" if r > 0 else "Negative"
                strength = "Strong" if abs(r) > 0.7 else "Moderate" if abs(r) > 0.4 else "Weak"
                add_chart_to_pdf(fig, f"{col1} vs {col2}: r={r:.3f} ({direction}, {strength})", y)
            except:
                write_line(f"  Correlation chart unavailable: {col1} vs {col2}", 10)
    
    # FOOTER
    c.setFont("Helvetica", 9)
    c.setFillColor(HexColor('#4A4A4A'))
    y = 40
    c.drawString(margin, y, "Survey Data Analyzer Pro - Complete Visual Analysis Report")
    c.drawString(margin, y-15, f"📈 {len(df)} rows | {len(df.columns)} variables | Charts embedded")
    
    c.save()
    buffer.seek(0)
    return buffer

# ===== MAIN APP =====
def main():
    # Session state initialization
    for key in ['dark_mode', 'language']:
        if key not in st.session_state:
            st.session_state[key] = False if key == 'dark_mode' else 'EN'
    
    # Header dengan 6 bahasa
    col_header1, col_header2, col_header3 = st.columns([3, 1, 1])
    with col_header1:
        texts = TEXTS[st.session_state.language]
        st.title(texts['title'])
        st.caption(texts['subtitle'])
    
    with col_header2:
        lang_options = ['EN', 'ID', 'JP', 'KR', 'CN', 'AR']
        lang_index = lang_options.index(st.session_state.language)
        st.session_state.language = st.selectbox(
            texts['language'], lang_options, index=lang_index, key='lang_select'
        )
    
    with col_header3:
        st.session_state.dark_mode = st.checkbox(texts['dark_mode'], st.session_state.dark_mode)
    
    load_css(st.session_state.dark_mode)
    texts = TEXTS[st.session_state.language]
    
    # File upload
    uploaded_file = st.file_uploader(texts['upload_label'], type=['csv', 'xls', 'xlsx'])
    if not uploaded_file:
        st.warning(texts['no_file'])
        st.stop()
    
    df = load_data(uploaded_file)
    if df is None:
        st.error(texts['upload_error'])
        st.stop()
    
    # Data summary cards
    st.markdown('<div class="main-card">', unsafe_allow_html=True)
    st.markdown(f"### 📋 {texts['preview_title']}")
    col1, col2, col3, col4 = st.columns(4)
    with col1: st.metric(texts['rows'], df.shape[0])
    with col2: st.metric(texts['columns'], df.shape[1])
    with col3: st.metric(texts['num_numeric'], len(df.select_dtypes(np.number).columns))
    with col4: st.metric(texts['num_non_numeric'], len(df.select_dtypes(exclude=np.number).columns))
    st.markdown('</div>', unsafe_allow_html=True)
    
    # Data preview
    with st.expander(f"👀 {texts['preview_title']} (1000 baris pertama)"):
        st.dataframe(df.head(1000), use_container_width=True)
    
    # Filter
    cat_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
    if cat_cols:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.markdown(f"### {texts['filter_label']}")
        selected_col = st.selectbox(texts['select_column'], [None] + cat_cols[:10])
        if selected_col:
            values = df[selected_col].dropna().unique()[:20]
            selected_values = st.multiselect(texts['select_values'], values)
            if selected_values:
                df = df[df[selected_col].isin(selected_values)]
                st.success(f"✅ {len(df)} rows after filtering")
        st.markdown('</div>', unsafe_allow_html=True)
    
    # TABS dengan 6 bahasa
    tab1, tab2, tab3, tab4 = st.tabs([
        texts['tab_descriptive'], texts['tab_visual'], 
        texts['tab_corr'], texts['tab_text']
    ])
    
    # Tab 1: Descriptive Stats
    with tab1:
        st.markdown(f'<div class="stats-card"><h3>{texts["descriptive_stats"]}</h3></div>', unsafe_allow_html=True)
        stats_df = get_stats_table(df)
        if not stats_df.empty:
            st.dataframe(stats_df, use_container_width=True, height=400)
        
        if cat_cols:
            st.markdown('<div class="main-card">', unsafe_allow_html=True)
            cat_col = st.selectbox(texts['freq_table'], cat_cols[:10])
            if cat_col:
                freq_df = frequency_tables(df, cat_col)
                st.dataframe(freq_df.head(15), use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)
    
    # Tab 2: Visualizations
    with tab2:
        numeric_cols = df.select_dtypes(np.number).columns.tolist()
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown('<div class="metric-card"><h4>📊 Distribution</h4></div>', unsafe_allow_html=True)
            num_col = st.selectbox(texts['select_num_col'], numeric_cols, key='viz1')
            if num_col:
                fig = visualize_data(df, num_col=num_col)
                st.pyplot(fig)
        
        with col2:
            st.markdown('<div class="metric-card"><h4>🔗 Scatter Plot</h4></div>', unsafe_allow_html=True)
            num_col_x = st.selectbox(texts['select_num_col'], numeric_cols, key='viz2_x')
            num_col_y = st.selectbox(texts['select_num_col_2'], numeric_cols, key='viz2_y')
            if num_col_x and num_col_y and num_col_x != num_col_y:
                fig = visualize_data(df, num_col=num_col_x, num_col2=num_col_y)
                st.pyplot(fig)
    
    # Tab 3: Correlations
    with tab3:
        st.markdown('<div class="stats-card"><h3>🔗 Association Analysis</h3></div>', unsafe_allow_html=True)
        numeric_cols = df.select_dtypes(np.number).columns.tolist()
        
        col_c1, col_c2 = st.columns(2)
        with col_c1:
            st.markdown('<div class="metric-card"><h4>X Variable</h4></div>', unsafe_allow_html=True)
            x_col = st.selectbox(texts['select_num_col'], numeric_cols, key='corr_x')
        with col_c2:
            st.markdown('<div class="metric-card"><h4>Y Variable</h4></div>', unsafe_allow_html=True)
            y_col = st.selectbox(texts['select_num_col_2'], numeric_cols, key='corr_y')
        
        if x_col and y_col and x_col != y_col:
            result = correlation_analysis(df, x_col, y_col)
            if result:
                st.markdown('<div class="main-card">', unsafe_allow_html=True)
                pearson = result['pearson']
                spearman = result['spearman']
                st.markdown(f"""
                **Pearson**: r={pearson[0]:.3f}, p={pearson[1]:.4f} ({pearson[2]})
                **Spearman**: ρ={spearman[0]:.3f}, p={spearman[1]:.4f} ({spearman[2]})
                """)
                fig = visualize_data(df, num_col=x_col, num_col2=y_col)
                st.pyplot(fig)
                st.markdown('</div>', unsafe_allow_html=True)
    
    # Tab 4: Text Analysis
    with tab4:
        text_cols = df.select_dtypes(include='object').columns.tolist()
        if text_cols:
            st.markdown('<div class="main-card">', unsafe_allow_html=True)
            text_col = st.selectbox(texts['select_text_col'], text_cols)
            if text_col:
                tokens = preprocess_text_series(df[text_col])
                st.metric("Total Tokens", len(tokens))
                
                counter = Counter(tokens)
                word_freq = pd.DataFrame(counter.most_common(20), columns=['Word', 'Count'])
                st.dataframe(word_freq, use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)
        else:
            st.info("No text columns found.")
    
    # PDF Export
    st.markdown('<div class="metric-card">', unsafe_allow_html=True)
    if st.button(TEXTS[st.session_state.language]['export_pdf'], type="primary"):
        with st.spinner('Generating PDF report...'):
            pdf_buffer = build_pdf_report(df, TEXTS[st.session_state.language])
            st.download_button(
                label=TEXTS[st.session_state.language]['download_ready'],
                data=pdf_buffer.getvalue(),
                file_name='survey_analysis_report.pdf',
                mime='application/pdf'
            )
    st.markdown('</div>', unsafe_allow_html=True)

if __name__ == '__main__':
    main()
