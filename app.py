import os
import re
import fitz  # PyMuPDF
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# --- Konfigurace stránky ---
st.set_page_config(
    page_title="Příručky Průmyslových Robotů",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Profesionální CSS styling (Clean Corporate Look) ---
st.markdown("""
<style>
    /* Základní úprava pozadí a písma */
    .stApp {
        background-color: #f2f3ef;
        color: #022831;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
    }

    /* --- ÚPRAVA POSTRANNÍHO PANELU --- */
    [data-testid="stSidebar"] {
        background-color: #95b391; 
        color: #022831;
    }
    
    /* Úprava hlavičky */
    .main-header {
        padding: 1.5rem 0 1rem 0;
        border-bottom: 1px solid #dee2e6;
        margin-bottom: 2rem;
    }
    .main-header h1 {
        font-weight: 700;
        color: #1a252f;
        font-size: 1.8rem;
        margin: 0;
    }
    .main-header p {
        color: #6c757d;
        font-size: 0.95rem;
        margin-top: 0.3rem;
    }

    /* Karta výsledků */
    .result-card {
        background-color: #ffffff;
        border: 1px solid #e9ecef;
        border-radius: 6px;
        padding: 1.25rem;
        margin-bottom: 1rem;
        box-shadow: 0 1px 3px rgba(0,0,0,0.05);
    }
    
    /* Značky robotů (Badges) */
    .brand-badge {
        display: inline-block;
        padding: 0.25em 0.6em;
        font-size: 75%;
        font-weight: 700;
        border-radius: 4px;
        color: #fff;
        background-color: #5c6e4e;
        text-transform: uppercase;
        margin-right: 0.5rem;
    }
    
    .page-badge {
        display: inline-block;
        padding: 0.25em 0.6em;
        font-size: 75%;
        font-weight: 600;
        border-radius: 4px;
        color: #495057;
        background-color: #e9ecef;
    }

    /* Zvýraznění hledaného textu */
    mark {
        background-color: #fff3cd;
        color: #664d03;
        padding: 0.1em 0.3em;
        border-radius: 2px;
    }
</style>
""", unsafe_allow_html=True)

STORAGE_DIR = "manuals"
KNOWN_BRANDS = ["CLOOS", "FANUC", "IGM", "KUKA"]

# --- DIAGNOSTIKA (přidejte přesně sem) ---
st.warning("🔍 **DIAGNOSTIKA SLOŽEK:**")
if os.path.exists(STORAGE_DIR):
    st.write(f"Složka `{STORAGE_DIR}` existuje.")
    st.write("Obsah složky:", os.listdir(STORAGE_DIR))
else:
    st.error(f"Složka `{STORAGE_DIR}` na serveru NEEXISTUJE!")
# ------------------------------------------

# --- Pomocné funkce ---
@st.cache_data(show_spinner=False)
def extract_text_from_pdfs(storage_path):
    """Načte text ze všech uložených PDF a rozdělený po stránkách s bezpečným ošetřením."""
    documents = []
    if not os.path.exists(storage_path):
        return documents
        
    for brand_folder in os.listdir(storage_path):
        brand_path = os.path.join(storage_path, brand_folder)
        if os.path.isdir(brand_path):
            for file in os.listdir(brand_path):
                if file.lower().endswith(".pdf"):
                    pdf_path = os.path.join(brand_path, file)
                    print(f"Načítám PDF: {file}...")
                    try:
                        doc = fitz.open(pdf_path)
                        for page_num in range(len(doc)):
                            try:
                                page = doc[page_num]
                                text = page.get_text("text")
                                if text and text.strip():
                                    documents.append({
                                        "brand": brand_folder,
                                        "filename": file,
                                        "page": page_num + 1,
                                        "text": text,
                                        "path": pdf_path
                                    })
                            except Exception as page_e:
                                print(f"Chyba na straně {page_num + 1} v {file}: {page_e}")
                        doc.close()
                    except Exception as e:
                        print(f"Chyba při otevírání souboru {file}: {e}")
    print(f"Celkem načteno {len(documents)} stran.")
    return documents

def highlight_keywords(text, query):
    """Zvýrazní hledaná slova v textu a vytvoří přehledný výňatek (snippet)."""
    stop_words = ["jak", "kde", "co", "pro", "před", "robotu", "robot", "udělat", "nastavit"]
    words = [re.escape(w) for w in query.split() if len(w) > 2 and w.lower() not in stop_words]
    
    if not words:
        words = [re.escape(w) for w in query.split() if len(w) > 1]
        
    if not words:
        return text[:400] + "..."
    
    pattern = re.compile(r'(' + '|'.join(words) + r')', re.IGNORECASE)
    matches = list(pattern.finditer(text))
    
    if not matches:
        return text[:400] + "..."
    
    first_match = matches[0]
    start = max(0, first_match.start() - 150)
    end = min(len(text), first_match.end() + 250)
    
    snippet = text[start:end].replace("\n", " ")
    snippet = pattern.sub(r'<mark>\1</mark>', snippet)
    
    prefix = "..." if start > 0 else ""
    suffix = "..." if end < len(text) else ""
    return f"{prefix}{snippet}{suffix}"

def get_page_image(pdf_path, page_num):
    """Vyřízne konkrétní stránku z PDF a vrátí ji jako obrázek (PNG)."""
    try:
        doc = fitz.open(pdf_path)
        page = doc.load_page(page_num - 1)
        pix = page.get_pixmap(dpi=150)
        img_bytes = pix.tobytes("png")
        doc.close()
        return img_bytes
    except Exception as e:
        print(f"Chyba při vytváření obrázku str. {page_num}: {e}")
        return None

# --- Postranní panel (Správa manuálů) ---
with st.sidebar:
    st.title("🤖 Robotpedia")
    st.write("Nahrávání nových příruček podle značky.")
    
    if "uploader_key" not in st.session_state:
        st.session_state.uploader_key = 0
    
    brand_input = st.selectbox("Vyberte značku robota:", KNOWN_BRANDS)
    
    uploaded_files = st.file_uploader(
        "Vyberte PDF manuály", 
        type=["pdf"], 
        accept_multiple_files=True,
        key=f"uploader_{st.session_state.uploader_key}"
    )
    
    if st.button("Uložit manuály do systému", width="stretch"):
        if uploaded_files and brand_input:
            with st.spinner("Ukládám a zpracovávám dokumenty..."):
                clean_brand = brand_input.strip().upper()
                target_dir = os.path.join(STORAGE_DIR, clean_brand)
                os.makedirs(target_dir, exist_ok=True)
                
                for file in uploaded_files:
                    file_path = os.path.join(target_dir, file.name)
                    with open(file_path, "wb") as f:
                        f.write(file.getbuffer())
                
                st.cache_data.clear()
            st.success(f"Uloženo {len(uploaded_files)} souborů pro značku {clean_brand}.")
            
            st.session_state.uploader_key += 1
            st.rerun()
        else:
            st.warning("Vyberte značku a alespoň jedno PDF.")

    st.markdown("---")
    st.subheader("Uložené značky a soubory")
    if os.path.exists(STORAGE_DIR):
        for b in sorted(os.listdir(STORAGE_DIR)):
            b_path = os.path.join(STORAGE_DIR, b)
            if os.path.isdir(b_path):
                files = os.listdir(b_path)
                with st.expander(f"{b} ({len(files)})"):
                    for f in files:
                        st.caption(f"• {f}")

# --- Hlavní plocha ---
st.markdown("""
<div class="main-header">
    <h1>Vyhledávač v dokumentaci průmyslových robotů</h1>
    <p>Centrální vyhledávání v technických manuálech, kódech chyb a programovacích instrukcích.</p>
</div>
""", unsafe_allow_html=True)

# Načtení dokumentů
with st.spinner("Nahrávám databázi příruček..."):
    docs = extract_text_from_pdfs(STORAGE_DIR)

# Filtry a Vyhledávací pole
col_search, col_filter = st.columns([3, 1])

with col_filter:
    all_brands = ["Všechny značky"] + sorted(list(set(d["brand"] for d in docs))) if docs else ["Všechny značky"]
    selected_brand = st.selectbox("Filtr značky:", all_brands, key="brand_filter_select")

with col_search:
    query = st.text_input("Zadejte hledaný pojem, příkaz nebo kód chyby:", placeholder="např. PTP movement, Axis error 102, TCP calibration...")

# Zpracování vyhledávání
if query.strip():
    if not docs:
        st.info("V systému zatím nejsou nahrané žádné PDF manuály. Nahrajte je v levém panelu.")
    else:
        if selected_brand != "Všechny značky":
            filtered_docs = [d for d in docs if d["brand"] == selected_brand]
        else:
            filtered_docs = docs

        if not filtered_docs:
            st.warning(f"Pro značku '{selected_brand}' nebyly nalezeny žádné dokumenty.")
        else:
            with st.spinner("Prohledávám manuály..."):
                corpus = [d["text"] for d in filtered_docs]
                vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words=None)
                
                try:
                    tfidf_matrix = vectorizer.fit_transform(corpus)
                    query_vec = vectorizer.transform([query])
                    cosine_sim = cosine_similarity(query_vec, tfidf_matrix).flatten()
                    
                    top_indices = cosine_sim.argsort()[::-1]
                    
                    results_found = 0
                    found_results_list = []
                    for idx in top_indices:
                        score = cosine_sim[idx]
                        if score < 0.03:
                            break
                        doc = filtered_docs[idx]
                        snippet = highlight_keywords(doc["text"], query)
                        found_results_list.append((doc, snippet))
                        results_found += 1

                except Exception as e:
                    st.error(f"Chyba při zpracování vyhledávání: {e}")
                    found_results_list = []

            if results_found > 0:
                st.subheader("Výsledky vyhledávání")
                for idx, (doc, snippet) in enumerate(found_results_list):
                    st.markdown(f"""
                    <div class="result-card">
                        <div>
                            <span class="brand-badge">{doc['brand']}</span>
                            <strong>{doc['filename']}</strong>
                            <span class="page-badge">Strana {doc['page']}</span>
                        </div>
                        <div style="margin-top: 0.8rem; font-size: 0.95rem; line-height: 1.5; color: #333;">
                            {snippet}
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    col_btn1, col_btn2 = st.columns([3, 1])
                    
                    with col_btn1:
                        with st.expander(f"👁️ Zobrazit náhled strany {doc['page']} z {doc['filename']}"):
                            img_data = get_page_image(doc["path"], doc["page"])
                            if img_data:
                                st.image(img_data, caption=f"Strana {doc['page']} — {doc['filename']}", width="stretch")
                    
                    with col_btn2:
                        with open(doc["path"], "rb") as f:
                            st.download_button(
                                label="📄 Stáhnout PDF",
                                data=f.read(),
                                file_name=doc['filename'],
                                mime="application/pdf",
                                key=f"dl_{doc['brand']}_{doc['filename']}_{doc['page']}_{idx}"
                            )
                    
                    st.markdown("<br>", unsafe_allow_html=True)
            else:
                st.info(f"Pro zadaný dotaz nebyly v manuálech značky '{selected_brand}' nalezeny žádné odpovídající úseky.")
else:
    st.info("💡 Zadejte klíčové slovo do vyhledávacího pole výše pro zahájení prohledávání dokumentace.")
