import threading, tkinter as tk
from tkinter import filedialog, messagebox
import customtkinter as ctk
import pandas as pd
import core

G, DG, LG, BG, TXT, SUB, BORDER = "#16A36A", "#087A50", "#E5F6ED", "#F7FAF8", "#202B25", "#84918A", "#E5ECE7"
COL = {"POSITIVE": "#16A36A", "NEGATIVE": "#EF4444", "NEUTRAL": "#F59E0B"}
ctk.set_appearance_mode("light")

class App(ctk.CTk):
    def __init__(self):
        super().__init__(); self.title("E-commerce Review Analysis System"); self.geometry("1200x760"); self.configure(fg_color=BG)
        self.grid_columnconfigure(1, weight=1); self.grid_rowconfigure(0, weight=1)
        side = ctk.CTkFrame(self, fg_color="white", corner_radius=0, width=210); side.grid(row=0, column=0, sticky="ns")
        ctk.CTkLabel(side, text="◆ ZaBir HaSan", font=("Segoe UI", 18, "bold"), text_color=DG).pack(padx=18, pady=24)
        self.main = ctk.CTkFrame(self, fg_color=BG); self.main.grid(row=0, column=1, sticky="nsew", padx=18, pady=14)
        self.pages = {"Dashboard": self.dashboard, "Review Analysis": self.review, "Batch Analysis": self.batch,
                      "ML Center": self.ml, "Review History": self.history, "Settings": self.settings}
        self.btns = {}
        for n in self.pages:
            b = ctk.CTkButton(side, text=n, anchor="w", fg_color="transparent", text_color=TXT, hover_color=LG, height=38,
                              command=lambda n=n: self.show(n)); b.pack(fill="x", padx=12, pady=2); self.btns[n] = b
        self.show("Dashboard")

    def show(self, name):
        for w in self.main.winfo_children(): w.destroy()
        for n, b in self.btns.items(): b.configure(fg_color=G if n == name else "transparent", text_color="white" if n == name else TXT)
        ctk.CTkLabel(self.main, text=name, font=("Segoe UI", 24, "bold"), text_color=TXT).pack(anchor="w", pady=(0, 10))
        body = ctk.CTkScrollableFrame(self.main, fg_color=BG); body.pack(fill="both", expand=True); self.pages[name](body)

    def limit_entry(self, p, default):
        r = ctk.CTkFrame(p, fg_color="transparent"); r.pack(anchor="w")
        ctk.CTkLabel(r, text="Max rows to load (blank = all):", text_color=SUB).pack(side="left")
        e = ctk.CTkEntry(r, width=90); e.insert(0, str(default)); e.pack(side="left", padx=6); return e

    def load_async(self, path, limit_entry, st, cb):
        try: n = int(limit_entry.get()) if limit_entry.get().strip() else None
        except ValueError: return messagebox.showerror("Input", "Max rows must be a whole number.")
        st.configure(text="Loading file... please wait (the window stays usable).")
        self.bg(lambda: core.read_table(path, n), lambda df, e: messagebox.showerror("File", f"Could not read file: {e}") if e else cb(df))

    def card(self, p, **kw): return ctk.CTkFrame(p, fg_color="white", corner_radius=14, border_width=1, border_color=BORDER, **kw)
    def btn(self, p, t, cmd): return ctk.CTkButton(p, text=t, command=cmd, fg_color=G, hover_color=DG, corner_radius=10)
    def bg(self, fn, done):
        def run():
            try: r = fn(); self.after(0, lambda: done(r, None))
            except Exception as e: self.after(0, lambda e=e: done(None, e))
        threading.Thread(target=run, daemon=True).start()

    # ---- pages ----
    def dashboard(self, p):
        s = core.stats()
        if not s["n"]:
            c = self.card(p); c.pack(fill="x", pady=20)
            ctk.CTkLabel(c, text="No analyzed reviews yet.\nTrain a model in ML Center, then analyze reviews.", text_color=SUB, font=("Segoe UI", 15)).pack(pady=50); return
        row = ctk.CTkFrame(p, fg_color="transparent"); row.pack(fill="x")
        sat = f"{100 * s['pos'] / s['n']:.1f}%"
        for t, v, c in [("Reviews", s["n"], TXT), ("Positive", s["pos"], COL["POSITIVE"]), ("Negative", s["neg"], COL["NEGATIVE"]), ("Neutral", s["neu"], COL["NEUTRAL"]),
                        ("Avg rating", f"{s['avg']:.2f}" if s["avg"] else "n/a", TXT), ("Positive share*", sat, DG), ("Products", s["products"], TXT)]:
            k = self.card(row); k.pack(side="left", expand=True, fill="x", padx=4)
            ctk.CTkLabel(k, text=str(v), font=("Segoe UI", 22, "bold"), text_color=c).pack(padx=12, pady=(10, 0)); ctk.CTkLabel(k, text=t, text_color=SUB).pack(pady=(0, 10))
        ctk.CTkLabel(p, text="*Share of reviews classified positive; not verified customer satisfaction.", text_color=SUB).pack(anchor="w")
        c = self.card(p); c.pack(fill="x", pady=8)
        m = s["model"]; ctk.CTkLabel(c, text=f"Active model: {m['name']} · trained {m['trained_at']} · macro-F1 {m['macro_f1']:.3f} · labels: {m['label_source']}" if m else "Active model: none (VADER fallback)", text_color=TXT).pack(anchor="w", padx=14, pady=10)
        c = self.card(p); c.pack(fill="x", pady=4)
        ctk.CTkLabel(c, text="Top products by positive probability: " + "; ".join(f"{r['name']} ({r['n']})" for r in s["top"]), text_color=TXT, wraplength=900, justify="left").pack(anchor="w", padx=14, pady=8)
        ctk.CTkLabel(c, text="Most reported complaints (aspects): " + ", ".join(f"{r['aspect']} ({r['n']})" for r in s["complaints"]) if s["complaints"] else "No negative aspects yet.", text_color=TXT).pack(anchor="w", padx=14, pady=8)

    def review(self, p):
        f = self.card(p); f.pack(fill="x"); e = {}
        for l in ["Product Name", "Category", "Rating (1-5, optional)", "Review Date (optional)"]:
            ctk.CTkLabel(f, text=l, text_color=SUB).pack(anchor="w", padx=14, pady=(8, 0)); e[l] = ctk.CTkEntry(f, width=420); e[l].pack(anchor="w", padx=14)
        ctk.CTkLabel(f, text="Customer Review", text_color=SUB).pack(anchor="w", padx=14, pady=(8, 0))
        box = ctk.CTkTextbox(f, height=120); box.pack(fill="x", padx=14, pady=4)
        out = ctk.CTkTextbox(p, height=300, font=("Segoe UI", 13)); out.pack(fill="x", pady=10); last = {}
        def analyze():
            t = box.get("1.0", "end").strip()
            if len(t) < 5: return messagebox.showwarning("Input", "Enter a review (5+ characters).")
            r = core.predict(t); a = core.aspects(t); last.update(r=r, a=a, t=t)
            out.delete("1.0", "end")
            out.insert("end", f"Sentiment: {r['label']}   (probability of predicted class {r['probability']:.1%})\nMethod: {r['method']}\n"
                f"POS {r['probs']['POSITIVE']:.1%} | NEG {r['probs']['NEGATIVE']:.1%} | NEU {r['probs']['NEUTRAL']:.1%}\n"
                "Note: probability is the model's class score, not a guarantee of correctness.\n\n"
                f"Keywords: {', '.join(core.keywords([t], 8))}\nAspects (rule-based): {', '.join(f'{x}: {y}' for x, y in a) or 'none detected'}\n\n{core.summarize([t], 1)}")
        def save():
            if not last: return messagebox.showinfo("Save", "Analyze a review first.")
            try: rating = float(e["Rating (1-5, optional)"].get()) if e["Rating (1-5, optional)"].get() else None
            except ValueError: return messagebox.showerror("Input", "Rating must be a number.")
            core.save_review(e["Product Name"].get().strip(), e["Category"].get().strip(), last["t"], rating, e["Review Date (optional)"].get().strip(), last["r"], last["a"])
            messagebox.showinfo("Saved", "Analysis saved to history.")
        def clear():
            box.delete("1.0", "end"); out.delete("1.0", "end"); last.clear(); [x.delete(0, "end") for x in e.values()]
        r = ctk.CTkFrame(f, fg_color="transparent"); r.pack(anchor="w", padx=14, pady=10)
        for t, c in [("Analyze Review", analyze), ("Save Analysis", save), ("Clear Form", clear)]: self.btn(r, t, c).pack(side="left", padx=4)

    def mapper(self, p, df, fields):
        cols = ["(none)"] + list(df.columns); vs = {}
        for fl in fields:
            r = ctk.CTkFrame(p, fg_color="transparent"); r.pack(anchor="w"); ctk.CTkLabel(r, text=fl, width=130, anchor="w").pack(side="left")
            guess = next((c for c in df.columns if fl.split("_")[-1] in c.lower() or fl in c.lower()), "(none)")
            vs[fl] = ctk.StringVar(value=guess); ctk.CTkOptionMenu(r, values=cols, variable=vs[fl], fg_color=G, button_color=DG).pack(side="left", pady=2)
        return vs

    def batch(self, p):
        st = ctk.CTkLabel(p, text="Load a CSV/Excel file.", text_color=SUB); st.pack(anchor="w"); holder = ctk.CTkFrame(p, fg_color="transparent"); holder.pack(fill="x"); S = {}
        def load():
            path = filedialog.askopenfilename(filetypes=[("Data", "*.csv *.xlsx *.xls")])
            if not path: return
            self.load_async(path, lim, st, loaded)
        def loaded(df):
            S["df"] = df
            for w in holder.winfo_children(): w.destroy()
            st.configure(text=f"{len(df)} rows, {len(df.columns)} columns. Map columns:")
            S["m"] = self.mapper(holder, df, ["review_text", "product_name", "product_category", "rating", "review_date"]); self.btn(holder, "Analyze & Save", run).pack(pady=8)
        def run():
            m = {k: v.get() for k, v in S["m"].items()}
            if m["review_text"] == "(none)": return messagebox.showerror("Mapping", "review_text must be mapped.")
            df = S["df"]; g = lambda k: df[m[k]] if m[k] != "(none)" else pd.Series([None] * len(df))
            T, P, C, R, D = g("review_text"), g("product_name"), g("product_category"), g("rating"), g("review_date")
            def job():
                ok, bad = 0, []
                for i in range(len(df)):
                    t = T.iloc[i]
                    if pd.isna(t) or len(str(t).strip()) < 5: bad.append(i + 2); continue
                    t = str(t); r = core.predict(t); rt = pd.to_numeric(R.iloc[i], errors="coerce")
                    core.save_review(None if pd.isna(P.iloc[i]) else str(P.iloc[i]), None if pd.isna(C.iloc[i]) else str(C.iloc[i]), t, None if pd.isna(rt) else float(rt),
                                     None if pd.isna(D.iloc[i]) else str(D.iloc[i]), r, core.aspects(t)); ok += 1
                    if i % 50 == 0: self.after(0, lambda i=i: st.configure(text=f"Processed {i}/{len(df)}..."))
                return ok, bad
            st.configure(text="Processing...")
            self.bg(job, lambda r, e: st.configure(text=f"Error: {e}") if e else st.configure(text=f"Saved {r[0]} reviews. Skipped {len(r[1])} invalid rows (file rows: {r[1][:30]}{'...' if len(r[1]) > 30 else ''})."))
        lim = self.limit_entry(p, 2000)
        self.btn(p, "Upload Dataset", load).pack(anchor="w", pady=6)

    def ml(self, p):
        st = ctk.CTkLabel(p, text="Load a training dataset.", text_color=SUB); st.pack(anchor="w"); holder = ctk.CTkFrame(p, fg_color="transparent"); holder.pack(fill="x"); S = {}
        res = ctk.CTkTextbox(p, height=260, font=("Consolas", 12)); res.pack(fill="x", pady=8)
        def load():
            path = filedialog.askopenfilename(filetypes=[("Data", "*.csv *.xlsx *.xls")])
            if not path: return
            self.load_async(path, lim, st, loaded)
        def loaded(df):
            S["df"] = df; [w.destroy() for w in holder.winfo_children()]
            st.configure(text=f"{df.shape[0]} rows x {df.shape[1]} cols | missing: {int(df.isna().sum().sum())}")
            S["m"] = self.mapper(holder, df, ["review_text", "sentiment", "rating"])
            ctk.CTkLabel(holder, text="If 'sentiment' is (none), labels are derived from rating (proxy labels, not human annotation).", text_color=SUB).pack(anchor="w")
            self.btn(holder, "Train & Compare Models", train).pack(pady=6)
        def train():
            m = {k: v.get() for k, v in S["m"].items()}; df = S["df"].copy()
            if m["review_text"] == "(none)": return messagebox.showerror("Mapping", "Map review_text.")
            if m["sentiment"] != "(none)": lab, src = m["sentiment"], "provided sentiment column"
            elif m["rating"] != "(none)":
                df["_l"] = core.derive_labels(pd.to_numeric(df[m["rating"]], errors="coerce")); lab, src = "_l", "rating-derived (weak/proxy)"
                df = df.dropna(subset=["_l"])
            else: return messagebox.showerror("Mapping", "Map a sentiment or rating column.")
            res.delete("1.0", "end")
            self.bg(lambda: core.train(df, m["review_text"], lab, src, lambda s: self.after(0, lambda: st.configure(text=s))), done)
        def done(r, e):
            if e: st.configure(text="Training failed."); return messagebox.showerror("Training", str(e))
            rs, best = r; st.configure(text=f"Done. Best by macro-F1: {best} (saved).")
            res.insert("end", f"{'Model':26}{'Acc':>7}{'Prec':>7}{'Rec':>7}{'F1':>7}{'Sec':>7}\n")
            for x in rs: res.insert("end", f"{x['name']:26}{x['accuracy']:7.3f}{x['precision']:7.3f}{x['recall']:7.3f}{x['f1']:7.3f}{x['secs']:7.1f}\n")
            res.insert("end", f"\nSelected '{best}' by macro-F1 (not accuracy alone). Test split is stratified; TF-IDF is fit only on training data inside the Pipeline.\n")
            core.load_model()
        lim = self.limit_entry(p, 30000)
        self.btn(p, "Upload Training Dataset", load).pack(anchor="w", pady=6)

    def history(self, p):
        top = ctk.CTkFrame(p, fg_color="transparent"); top.pack(fill="x"); q = ctk.CTkEntry(top, placeholder_text="Search text/product", width=260); q.pack(side="left")
        sv = ctk.StringVar(value="ALL"); ctk.CTkOptionMenu(top, values=["ALL", "POSITIVE", "NEGATIVE", "NEUTRAL"], variable=sv, fg_color=G, button_color=DG).pack(side="left", padx=6)
        lst = ctk.CTkFrame(p, fg_color="transparent"); lst.pack(fill="both", expand=True, pady=8); rows = []
        def refresh():
            nonlocal rows; [w.destroy() for w in lst.winfo_children()]
            sql = "SELECT r.*, p.name pn, p.category pc FROM reviews r JOIN products p ON p.id=r.product_id WHERE (r.text LIKE ? OR p.name LIKE ?)"; a = [f"%{q.get()}%"] * 2
            if sv.get() != "ALL": sql += " AND r.sentiment=?"; a.append(sv.get())
            with core.conn() as c: rows = c.execute(sql + " ORDER BY r.id DESC LIMIT 200", a).fetchall()
            if not rows: ctk.CTkLabel(lst, text="No reviews found.", text_color=SUB).pack(pady=30)
            for r in rows:
                c = self.card(lst); c.pack(fill="x", pady=3)
                ctk.CTkLabel(c, text=f"{r['sentiment']} ({r['probability']:.0%}) · {r['pn']} · {r['analyzed_at']}", text_color=COL[r["sentiment"]], font=("Segoe UI", 12, "bold")).pack(anchor="w", padx=12, pady=(6, 0))
                ctk.CTkLabel(c, text=r["text"][:220], wraplength=820, justify="left", text_color=TXT).pack(anchor="w", padx=12)
                ctk.CTkButton(c, text="Delete", width=60, fg_color="#EF4444", command=lambda i=r["id"]: delete(i)).pack(anchor="e", padx=10, pady=4)
        def delete(i):
            if messagebox.askyesno("Delete", "Delete this review?"):
                with core.conn() as c: c.execute("DELETE FROM reviews WHERE id=?", (i,)); c.execute("DELETE FROM aspect_results WHERE review_id=?", (i,))
                refresh()
        def export():
            path = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV", "*.csv"), ("Excel", "*.xlsx")])
            if not path: return
            with core.conn() as c: df = pd.read_sql_query("SELECT r.id,p.name product,p.category,r.text,r.rating,r.sentiment,r.probability,r.analyzed_at FROM reviews r JOIN products p ON p.id=r.product_id", c)
            df.to_excel(path, index=False) if path.endswith(".xlsx") else df.to_csv(path, index=False)
        for t, c in [("Search", refresh), ("Export", export)]: self.btn(top, t, c).pack(side="left", padx=4)
        refresh()

    def settings(self, p):
        c = self.card(p); c.pack(fill="x")
        ctk.CTkLabel(c, text=f"Database: {core.DB}\nModel: {core.MODEL}\nPreprocessing: lowercase, HTML/URL/special-char removal, stopwords, TF-IDF (1-2 grams). No lemmatization in this build.", justify="left", text_color=TXT).pack(anchor="w", padx=14, pady=12)
        def bk():
            d = filedialog.asksaveasfilename(defaultextension=".db")
            if d: core.backup(d); messagebox.showinfo("Backup", "Done.")
        def rs():
            s = filedialog.askopenfilename(filetypes=[("DB", "*.db")])
            if s and messagebox.askyesno("Restore", "Replace current database?"): core.restore(s); messagebox.showinfo("Restore", "Done.")
        def wipe():
            if messagebox.askyesno("Clear", "Delete ALL reviews and aspects?"):
                with core.conn() as c: c.executescript("DELETE FROM aspect_results; DELETE FROM reviews; DELETE FROM products;")
        r = ctk.CTkFrame(p, fg_color="transparent"); r.pack(anchor="w", pady=8)
        for t, f in [("Backup DB", bk), ("Restore DB", rs), ("Clear Data", wipe)]: self.btn(r, t, f).pack(side="left", padx=4)

if __name__ == "__main__":
    core.conn().close(); core.load_model(); App().mainloop()
