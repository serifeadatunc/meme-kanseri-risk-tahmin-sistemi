import tkinter as tk
from tkinter import messagebox, filedialog, ttk
import pandas as pd
import numpy as np
import sqlite3
import os
from sklearn.ensemble import AdaBoostClassifier
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score

#veritabanıayarları
DB_NAME = 'Meme_Kanseri_Risk_Tahmin_Sistemi.db'

def init_db():
    try:
        conn = sqlite3.connect(DB_NAME)
        cursor = conn.cursor()
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT,
                surname TEXT,
                tc_no TEXT,
                age INTEGER,
                risk_score REAL,
                prediction TEXT,
                date TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        cursor.execute("SELECT COUNT(*) FROM history")
        if cursor.fetchone()[0] == 0:
            ornek_hastalar = [
                ('Ayşe', 'Yılmaz', '12345678901', 54, 0.84, 'Yüksek Risk', '2026-06-04 10:15:22'),
                ('Fatma', 'Kaya', '98765432102', 32, 0.11, 'Düşük Risk', '2026-06-04 11:40:05')
            ]
            cursor.executemany('INSERT INTO history (name, surname, tc_no, age, risk_score, prediction, date) VALUES (?, ?, ?, ?, ?, ?, ?)', ornek_hastalar)
            
        conn.commit()
        conn.close()
    except Exception as e:
        print(f"Veritabanı başlatma hatası: {e}")

def save_prediction(name, surname, tc_no, age, risk_score, prediction):
    try:
        conn = sqlite3.connect(DB_NAME)
        cursor = conn.cursor()
        cursor.execute('''
            INSERT INTO history (name, surname, tc_no, age, risk_score, prediction) 
            VALUES (?, ?, ?, ?, ?, ?)
        ''', (name, surname, tc_no, age, risk_score, prediction))
        conn.commit()
        conn.close()
        return True
    except Exception as e:
        messagebox.showerror("Veritabanı Hatası", f"Kaydedilemedi: {e}")
        return False

def get_history():
    try:
        conn = sqlite3.connect(DB_NAME)
        df = pd.read_sql_query("SELECT * FROM history ORDER BY id DESC", conn)
        conn.close()
        return df
    except Exception as e:
        print(f"Veri çekme hatası: {e}")
        return pd.DataFrame()

#otomatikveri
def generate_dummy_data_if_missing():
    
    if os.path.exists("dummy_dataset.csv"):
        try:
            old_df = pd.read_csv("dummy_dataset.csv")
            if old_df['Hedef_Kanser'].nunique() < 2:
                os.remove("dummy_dataset.csv")
        except:
            os.remove("dummy_dataset.csv")

    if not os.path.exists("dummy_dataset.csv"):
        np.random.seed(42)
        n = 300
        data = {'Yas': np.random.randint(20, 80, n)}
        binary_cols = ['Aile_Oykusu', 'Kitle_VarMi', 'Meme_Akinti', 'Koltukalti_Sislik', 'Sigara', 'Menopoz', 'Biyopsi', 'Mamografi_Supheli', 'Ultrason_Supheli', 'CA15_3_Yuksek', 'CEA_Yuksek', 'Kilo_Kaybi', 'Deri_Degisiklik', 'Meme_IceriCekilme', 'Hormon_Tedavisi', 'Ilk_Dogum_30YasUstu', 'Duzenli_Egzersiz', 'Obezite', 'Onceki_MemeHastaliği']
        
        for col in binary_cols:
            data[col] = np.random.randint(0, 2, n)
            
        df = pd.DataFrame(data)
        
        score = df[binary_cols].sum(axis=1) + (df['Yas'] > 50).astype(int) * 2
        df['Hedef_Kanser'] = (score > 10).astype(int)
        df.to_csv("dummy_dataset.csv", index=False)

#anauygulamakısmı
class BreastCancerApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Meme Kanseri Risk Tahmin Sistemi")
        self.root.geometry("950x750")
        self.root.configure(bg="black")
        
        self.model = None
        self.scaler = StandardScaler()
        self.imputer = SimpleImputer(strategy='mean')
        self.feature_columns = ['Yas', 'Aile_Oykusu', 'Kitle_VarMi', 'Meme_Akinti', 'Koltukalti_Sislik', 'Sigara', 'Menopoz', 'Biyopsi', 'Mamografi_Supheli', 'Ultrason_Supheli', 'CA15_3_Yuksek', 'CEA_Yuksek', 'Kilo_Kaybi', 'Deri_Degisiklik', 'Meme_IceriCekilme', 'Hormon_Tedavisi', 'Ilk_Dogum_30YasUstu', 'Duzenli_Egzersiz', 'Obezite', 'Onceki_MemeHastaliği']
        
        self.setup_ui()
        self.auto_train_if_needed()
        self.refresh_history()

    def setup_ui(self):
        self.style = ttk.Style()
        self.style.theme_use('clam')
        self.style.configure("TNotebook", background="black", borderwidth=0)
        self.style.configure("TNotebook.Tab", background="#222222", foreground="white", font=("Arial", 11, "bold"))
        self.style.map("TNotebook.Tab", background=[("selected", "#14b8a6")])
        self.style.configure("Treeview", background="#111", foreground="white", fieldbackground="#111", rowheight=25)
        self.style.configure("Treeview.Heading", background="#333", foreground="white")

        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill='both', expand=True, padx=10, pady=10)

        self.tab_predict = tk.Frame(self.notebook, bg="black")
        self.tab_history = tk.Frame(self.notebook, bg="black")
        
        self.notebook.add(self.tab_predict, text=" HASTA TAHMİNİ ")
        self.notebook.add(self.tab_history, text=" TAHMİN GEÇMİŞİ ")

        self.setup_predict_tab()
        self.setup_history_tab()

    def setup_predict_tab(self):
        canvas = tk.Canvas(self.tab_predict, bg="black", highlightthickness=0)
        scroll_y = tk.Scrollbar(self.tab_predict, orient="vertical", command=canvas.yview)
        self.form_frame = tk.Frame(canvas, bg="black")
        
        canvas.create_window((0, 0), window=self.form_frame, anchor="nw")
        canvas.configure(yscrollcommand=scroll_y.set)
        
        canvas.pack(side="left", fill="both", expand=True)
        scroll_y.pack(side="right", fill="y")
        self.form_frame.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))

        # Kimlik Bilgileri
        tk.Label(self.form_frame, text="Hasta Kimlik Bilgileri", font=("Arial", 14, "bold"), bg="black", fg="#14b8a6").grid(row=0, column=0, columnspan=2, pady=10, sticky="w", padx=20)
        
        fields = [("Adı:", "ent_name"), ("Soyadı:", "ent_surname"), ("TC Kimlik No:", "ent_tc")]
        for i, (label, attr) in enumerate(fields):
            tk.Label(self.form_frame, text=label, bg="black", fg="white", font=("Arial", 10, "bold")).grid(row=i+1, column=0, sticky="w", padx=20, pady=5)
            entry = tk.Entry(self.form_frame, bg="#222", fg="white", insertbackground="white", width=30)
            entry.grid(row=i+1, column=1, sticky="w", pady=5)
            setattr(self, attr, entry)

        # Sorular
        self.inputs = {}
        tk.Label(self.form_frame, text="Klinik Sorular", font=("Arial", 14, "bold"), bg="black", fg="#14b8a6").grid(row=4, column=0, columnspan=2, pady=10, sticky="w", padx=20)
        
        row_idx = 5
        for col in self.feature_columns:
            tk.Label(self.form_frame, text=f"{col}:", bg="black", fg="white", font=("Arial", 10)).grid(row=row_idx, column=0, sticky="w", padx=20, pady=2)
            if col == 'Yas':
                var = tk.StringVar(value="45")
                tk.Entry(self.form_frame, textvariable=var, width=10, bg="#222", fg="white", insertbackground="white").grid(row=row_idx, column=1, sticky="w")
            else:
                var = tk.IntVar(value=0)
                tk.Checkbutton(self.form_frame, text="Evet / Var", variable=var, bg="black", fg="white", selectcolor="black", activebackground="black").grid(row=row_idx, column=1, sticky="w")
            self.inputs[col] = var
            row_idx += 1

        
        btn_calc = tk.Button(self.form_frame, text="RİSKİ HESAPLA VE KAYDET", command=self.predict_risk, bg="#115e59", fg="white", font=("Arial", 12, "bold"), padx=25, pady=12, bd=0, activebackground="#14b8a6")
        btn_calc.grid(row=row_idx, column=0, columnspan=2, pady=25)
        
        self.lbl_result = tk.Label(self.form_frame, text="Sonuç: Bekleniyor...", font=("Arial", 16, "bold"), bg="black", fg="gray")
        self.lbl_result.grid(row=row_idx+1, column=0, columnspan=2, pady=10)

    def setup_history_tab(self):
        cols = ("ID", "Tarih", "Ad", "Soyad", "TC", "Yaş", "Risk", "Sonuç")
        self.tree = ttk.Treeview(self.tab_history, columns=cols, show="headings")
        for col in cols:
            self.tree.heading(col, text=col)
            self.tree.column(col, width=110, anchor="center")
        self.tree.pack(fill="both", expand=True, padx=10, pady=10)
        
        tk.Button(self.tab_history, text="LİSTEYİ YENİLE", command=self.refresh_history, bg="#222", fg="white", font=("Arial", 10, "bold"), bd=0, padx=10, pady=5).pack(pady=5)

    def auto_train_if_needed(self):
        generate_dummy_data_if_missing()
        df = pd.read_csv("dummy_dataset.csv")
        X = df[self.feature_columns]
        y = df['Hedef_Kanser']
        X_imputed = self.imputer.fit_transform(X)
        X_scaled = self.scaler.fit_transform(X_imputed)
        self.model = AdaBoostClassifier(n_estimators=50, random_state=42)
        self.model.fit(X_scaled, y)

    def predict_risk(self):
        try:
            name = self.ent_name.get().strip()
            surname = self.ent_surname.get().strip()
            tc = self.ent_tc.get().strip()

            if not name or not surname:
                messagebox.showwarning("Uyarı", "Lütfen hastanın Adı ve Soyadı bilgilerini doldurun!")
                return
            
            if len(tc) != 11 or not tc.isdigit():
                messagebox.showwarning("Uyarı", "TC Kimlik Numarası tam olarak 11 haneli bir sayı olmalıdır!")
                return

            yas_str = self.inputs['Yas'].get().strip()
            if not yas_str.isdigit():
                messagebox.showwarning("Uyarı", "Yaş alanına lütfen geçerli bir tam sayı girin!")
                return
            age = int(yas_str)

            input_data = []
            for col in self.feature_columns:
                if col == 'Yas':
                    input_data.append(float(age))
                else:
                    input_data.append(float(self.inputs[col].get()))

            input_df = pd.DataFrame([input_data], columns=self.feature_columns)
            imputed_data = self.imputer.transform(input_df)
            scaled_data = self.scaler.transform(imputed_data)
            
            
            prob_output = self.model.predict_proba(scaled_data)[0]
            prob = prob_output[1] if len(prob_output) > 1 else prob_output[0]
            
            res_text = "Yüksek Risk" if prob > 0.5 else "Düşük Risk"
            res_color = "#ff3333" if prob > 0.5 else "#00ff66"

            
            self.lbl_result.config(text=f"Sonuç: {res_text} (%{prob*100:.1f})", fg=res_color)

            
            success = save_prediction(name, surname, tc, age, round(float(prob), 2), res_text)
            
            if success:
                self.refresh_history() 
                messagebox.showinfo("Başarılı", f"{name} {surname} sisteme kaydedildi ve risk analizi tamamlandı!")
                
                
                self.ent_name.delete(0, tk.END)
                self.ent_surname.delete(0, tk.END)
                self.ent_tc.delete(0, tk.END)
            
            self.root.update_idletasks()

        except Exception as e:
            messagebox.showerror("Sistem Hatası", f"Hesaplama sırasında beklenmedik hata:\n{e}")

    def refresh_history(self):
        for item in self.tree.get_children():
            self.tree.delete(item)
        
        df = get_history()
        for _, r in df.iterrows():
            raw_tc = str(r['tc_no'])
            masked_tc = raw_tc[:3] + "******" + raw_tc[-2:] if len(raw_tc) == 11 else raw_tc
            self.tree.insert("", "end", values=(
                r['id'], 
                r['date'], 
                r['name'], 
                r['surname'], 
                masked_tc, 
                r['age'], 
                f"%{r['risk_score']*100:.0f}", 
                r['prediction']
            ))

if __name__ == "__main__":
    init_db()
    root = tk.Tk()
    app = BreastCancerApp(root)
    root.mainloop()
