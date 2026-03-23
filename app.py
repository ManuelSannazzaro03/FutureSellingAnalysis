import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import pandas as pd
import numpy as np
import math

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.arima.model import ARIMA

import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg


class ForecastApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Forecast Vendite")
        self.root.geometry("1200x800")

        self.df = None
        self.monthly_sales = None
        self.results_df = None
        self.future_forecast = None
        self.best_model_name = None

        self.file_path = tk.StringVar()
        self.date_col_var = tk.StringVar()
        self.sales_col_var = tk.StringVar()
        self.future_periods_var = tk.StringVar(value="6")

        self._build_ui()

    def _build_ui(self):
        top_frame = tk.Frame(self.root, padx=10, pady=10)
        top_frame.pack(fill="x")

        tk.Label(top_frame, text="File:").grid(row=0, column=0, sticky="w")
        tk.Entry(top_frame, textvariable=self.file_path, width=70).grid(row=0, column=1, padx=5)
        tk.Button(top_frame, text="Scegli file", command=self.load_file).grid(row=0, column=2, padx=5)

        tk.Label(top_frame, text="Colonna data:").grid(row=1, column=0, sticky="w", pady=8)
        self.date_combo = ttk.Combobox(top_frame, textvariable=self.date_col_var, state="readonly", width=30)
        self.date_combo.grid(row=1, column=1, sticky="w", padx=5)

        tk.Label(top_frame, text="Colonna vendite:").grid(row=2, column=0, sticky="w", pady=8)
        self.sales_combo = ttk.Combobox(top_frame, textvariable=self.sales_col_var, state="readonly", width=30)
        self.sales_combo.grid(row=2, column=1, sticky="w", padx=5)

        tk.Label(top_frame, text="Mesi futuri da prevedere:").grid(row=3, column=0, sticky="w", pady=8)
        tk.Entry(top_frame, textvariable=self.future_periods_var, width=10).grid(row=3, column=1, sticky="w", padx=5)

        tk.Button(top_frame, text="Esegui forecast", command=self.run_forecast, bg="#d9ead3").grid(
            row=4, column=1, sticky="w", pady=10
        )

        middle_frame = tk.Frame(self.root, padx=10, pady=5)
        middle_frame.pack(fill="x")

        tk.Label(middle_frame, text="Risultati modelli", font=("Arial", 12, "bold")).pack(anchor="w")

        self.tree = ttk.Treeview(middle_frame, columns=("Model", "MAE", "RMSE"), show="headings", height=6)
        self.tree.heading("Model", text="Model")
        self.tree.heading("MAE", text="MAE")
        self.tree.heading("RMSE", text="RMSE")
        self.tree.column("Model", width=250)
        self.tree.column("MAE", width=150)
        self.tree.column("RMSE", width=150)
        self.tree.pack(fill="x", pady=5)

        self.best_model_label = tk.Label(middle_frame, text="Miglior modello: -", font=("Arial", 11, "bold"))
        self.best_model_label.pack(anchor="w", pady=5)

        self.forecast_text = tk.Text(self.root, height=8, width=100)
        self.forecast_text.pack(fill="x", padx=10, pady=5)

        bottom_frame = tk.Frame(self.root, padx=10, pady=10)
        bottom_frame.pack(fill="both", expand=True)

        self.figure = plt.Figure(figsize=(10, 5), dpi=100)
        self.ax = self.figure.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.figure, master=bottom_frame)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

    def load_file(self):
        filetypes = [
            ("CSV files", "*.csv"),
            ("Excel files", "*.xlsx *.xls")
        ]
        path = filedialog.askopenfilename(title="Seleziona file", filetypes=filetypes)
        if not path:
            return

        try:
            if path.lower().endswith(".csv"):
                df = pd.read_csv(path)
            else:
                df = pd.read_excel(path)

            self.df = df
            self.file_path.set(path)

            cols = list(df.columns)
            self.date_combo["values"] = cols
            self.sales_combo["values"] = cols

            # tenta selezione automatica
            for c in cols:
                if "date" in c.lower():
                    self.date_col_var.set(c)
                    break

            for c in cols:
                if "sales" in c.lower():
                    self.sales_col_var.set(c)
                    break

            messagebox.showinfo("OK", f"File caricato correttamente.\nRighe: {df.shape[0]}, Colonne: {df.shape[1]}")
        except Exception as e:
            messagebox.showerror("Errore", f"Errore nel caricamento del file:\n{e}")

    def prepare_monthly_series(self, df, date_col, sales_col):
        data = df[[date_col, sales_col]].copy()
        data[date_col] = pd.to_datetime(data[date_col], errors="coerce")
        data[sales_col] = pd.to_numeric(data[sales_col], errors="coerce")

        data = data.dropna(subset=[date_col, sales_col])
        data = data.sort_values(date_col)

        monthly_sales = data.groupby(pd.Grouper(key=date_col, freq="ME"))[sales_col].sum().reset_index()
        monthly_sales.columns = ["date", "sales"]
        monthly_sales = monthly_sales.dropna()

        return monthly_sales

    def compute_metrics(self, y_true, y_pred):
        mae = mean_absolute_error(y_true, y_pred)
        rmse = math.sqrt(mean_squared_error(y_true, y_pred))
        return mae, rmse

    def run_forecast(self):
        if self.df is None:
            messagebox.showwarning("Attenzione", "Carica prima un file.")
            return

        date_col = self.date_col_var.get()
        sales_col = self.sales_col_var.get()

        if not date_col or not sales_col:
            messagebox.showwarning("Attenzione", "Seleziona colonna data e colonna vendite.")
            return

        try:
            future_periods = int(self.future_periods_var.get())
            if future_periods <= 0:
                raise ValueError
        except:
            messagebox.showwarning("Attenzione", "Inserisci un numero valido di mesi futuri.")
            return

        try:
            ts = self.prepare_monthly_series(self.df, date_col, sales_col)
            if len(ts) < 24:
                messagebox.showwarning(
                    "Attenzione",
                    f"La serie mensile ha solo {len(ts)} osservazioni. Meglio averne almeno 24."
                )
                return

            self.monthly_sales = ts

            # split base
            train = ts.iloc[:-6].copy()
            test = ts.iloc[-6:].copy()

            y_test = test["sales"]

            # -------------------------
            # Naive
            # -------------------------
            last_value = train["sales"].iloc[-1]
            naive_pred = np.repeat(last_value, len(test))
            mae_naive, rmse_naive = self.compute_metrics(y_test, naive_pred)

            # -------------------------
            # Linear Regression base
            # -------------------------
            ts_lag = ts.copy()
            ts_lag["lag1"] = ts_lag["sales"].shift(1)
            ts_lag["lag2"] = ts_lag["sales"].shift(2)
            ts_lag["lag3"] = ts_lag["sales"].shift(3)
            ts_lag = ts_lag.dropna().copy()

            train_lag = ts_lag.iloc[:-6].copy()
            test_lag = ts_lag.iloc[-6:].copy()

            X_train = train_lag[["lag1", "lag2", "lag3"]]
            y_train = train_lag["sales"]
            X_test = test_lag[["lag1", "lag2", "lag3"]]
            y_test_lr = test_lag["sales"]

            lr_model = LinearRegression()
            lr_model.fit(X_train, y_train)
            y_pred_lr = lr_model.predict(X_test)

            mae_lr, rmse_lr = self.compute_metrics(y_test_lr, y_pred_lr)

            # -------------------------
            # ARIMA
            # -------------------------
            y_train_arima = train["sales"]
            y_test_arima = test["sales"]

            arima_model = ARIMA(y_train_arima, order=(1, 1, 1))
            arima_fitted = arima_model.fit()
            y_pred_arima = arima_fitted.forecast(steps=len(y_test_arima))

            mae_arima, rmse_arima = self.compute_metrics(y_test_arima, y_pred_arima)

            # -------------------------
            # Linear Regression avanzata
            # -------------------------
            ts_lag2 = ts.copy()
            ts_lag2["lag1"] = ts_lag2["sales"].shift(1)
            ts_lag2["lag2"] = ts_lag2["sales"].shift(2)
            ts_lag2["lag3"] = ts_lag2["sales"].shift(3)
            ts_lag2["lag6"] = ts_lag2["sales"].shift(6)
            ts_lag2["lag12"] = ts_lag2["sales"].shift(12)
            ts_lag2["month"] = ts_lag2["date"].dt.month
            ts_lag2 = ts_lag2.dropna().copy()

            train2 = ts_lag2.iloc[:-6].copy()
            test2 = ts_lag2.iloc[-6:].copy()

            features = ["lag1", "lag2", "lag3", "lag6", "lag12", "month"]

            X_train2 = train2[features]
            y_train2 = train2["sales"]
            X_test2 = test2[features]
            y_test2 = test2["sales"]

            lr2_model = LinearRegression()
            lr2_model.fit(X_train2, y_train2)
            y_pred2 = lr2_model.predict(X_test2)

            mae_lr2, rmse_lr2 = self.compute_metrics(y_test2, y_pred2)

            # tabella risultati
            results = pd.DataFrame({
                "Model": ["Naive", "Linear Regression", "ARIMA(1,1,1)", "Linear Regression avanzata"],
                "MAE": [mae_naive, mae_lr, mae_arima, mae_lr2],
                "RMSE": [rmse_naive, rmse_lr, rmse_arima, rmse_lr2]
            }).sort_values("RMSE").reset_index(drop=True)

            self.results_df = results
            self.best_model_name = results.iloc[0]["Model"]

            # forecast futuro col modello migliore
            future_index = pd.date_range(
                start=ts["date"].iloc[-1],
                periods=future_periods + 1,
                freq="ME"
            )[1:]

            if self.best_model_name == "Naive":
                future_forecast = pd.Series(np.repeat(ts["sales"].iloc[-1], future_periods), index=future_index)

            elif self.best_model_name == "Linear Regression":
                history = ts["sales"].tolist()
                preds = []
                for _ in range(future_periods):
                    lag1 = history[-1]
                    lag2 = history[-2]
                    lag3 = history[-3]
                    X_future = pd.DataFrame([[lag1, lag2, lag3]], columns=["lag1", "lag2", "lag3"])
                    pred = lr_model.predict(X_future)[0]
                    preds.append(pred)
                    history.append(pred)
                future_forecast = pd.Series(preds, index=future_index)

            elif self.best_model_name == "ARIMA(1,1,1)":
                full_arima = ARIMA(ts["sales"], order=(1, 1, 1)).fit()
                preds = full_arima.forecast(steps=future_periods)
                future_forecast = pd.Series(preds.values, index=future_index)

            else:  # Linear Regression avanzata
                history_df = ts.copy()
                preds = []

                for future_date in future_index:
                    month_val = future_date.month
                    lag1 = history_df["sales"].iloc[-1]
                    lag2 = history_df["sales"].iloc[-2]
                    lag3 = history_df["sales"].iloc[-3]
                    lag6 = history_df["sales"].iloc[-6]
                    lag12 = history_df["sales"].iloc[-12]

                    X_future = pd.DataFrame(
                        [[lag1, lag2, lag3, lag6, lag12, month_val]],
                        columns=["lag1", "lag2", "lag3", "lag6", "lag12", "month"]
                    )

                    pred = lr2_model.predict(X_future)[0]
                    preds.append(pred)

                    history_df = pd.concat([
                        history_df,
                        pd.DataFrame({"date": [future_date], "sales": [pred]})
                    ], ignore_index=True)

                future_forecast = pd.Series(preds, index=future_index)

            self.future_forecast = future_forecast

            self.update_results_table()
            self.update_forecast_text()
            self.update_plot()

        except Exception as e:
            messagebox.showerror("Errore", f"Errore durante il forecast:\n{e}")

    def update_results_table(self):
        for row in self.tree.get_children():
            self.tree.delete(row)

        for _, row in self.results_df.iterrows():
            self.tree.insert("", "end", values=(
                row["Model"],
                f"{row['MAE']:.2f}",
                f"{row['RMSE']:.2f}"
            ))

        self.best_model_label.config(text=f"Miglior modello: {self.best_model_name}")

    def update_forecast_text(self):
        self.forecast_text.delete("1.0", tk.END)
        self.forecast_text.insert(tk.END, f"Miglior modello: {self.best_model_name}\n\n")
        self.forecast_text.insert(tk.END, "Forecast futuro:\n")

        for date, value in self.future_forecast.items():
            self.forecast_text.insert(tk.END, f"{date.strftime('%Y-%m-%d')} -> {value:.2f}\n")

    def update_plot(self):
        self.ax.clear()

        self.ax.plot(self.monthly_sales["date"], self.monthly_sales["sales"], label="Storico", marker="o")
        self.ax.plot(self.future_forecast.index, self.future_forecast.values, label="Forecast futuro", marker="o")

        self.ax.set_title(f"Andamento storico + forecast ({self.best_model_name})")
        self.ax.set_xlabel("Data")
        self.ax.set_ylabel("Sales")
        self.ax.grid(True)
        self.ax.legend()

        self.figure.autofmt_xdate()
        self.canvas.draw()


if __name__ == "__main__":
    root = tk.Tk()
    app = ForecastApp(root)
    root.mainloop()