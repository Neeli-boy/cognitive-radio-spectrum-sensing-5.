            height=300,
            paper_bgcolor="#102640",
            plot_bgcolor="#102640",
            font_color="white",
            yaxis={
                "range": [0, 110],
                "title": "Probability (%)",
                "gridcolor": "#29445f"
            },
            showlegend=False
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    # Input summary
    st.divider()

    st.markdown("### 🧮 Analysed Input Values")

    summary = pd.DataFrame({
        "Feature": FEATURES,
        "Input Value": [
            result["input"][feature]
            for feature in FEATURES
        ]
    })

    st.dataframe(
        summary,
        use_container_width=True,
        hide_index=True
    )


# =====================================================
# FEATURE IMPORTANCE
# =====================================================

st.divider()

st.markdown("## 🧠 MODEL FEATURE IMPORTANCE")

# Support both a direct RandomForest and GridSearchCV wrapper
importance_model = model

if hasattr(model, "best_estimator_"):
    importance_model = model.best_estimator_

if hasattr(importance_model, "feature_importances_"):

    importance_values = importance_model.feature_importances_

    importance_df = pd.DataFrame({
        "Feature": FEATURES,
        "Importance (%)": importance_values * 100
    })

    importance_df = importance_df.sort_values(
        "Importance (%)",
        ascending=True
    )

    importance_fig = px.bar(
        importance_df,
        x="Importance (%)",
        y="Feature",
        orientation="h",
        text=importance_df["Importance (%)"].map(
            lambda x: f"{x:.2f}%"
        )
    )

    importance_fig.update_traces(
        marker_color="#13b8c9",
        textposition="outside"
    )

    importance_fig.update_layout(
        paper_bgcolor="#102640",
        plot_bgcolor="#102640",
        font_color="white",
        height=300
    )

    st.plotly_chart(
        importance_fig,
        use_container_width=True
    )

else:

    st.info(
        "Feature importance is not exposed by the loaded model."
    )


# =====================================================
# FOOTER
# =====================================================

st.divider()

st.markdown("""
<p style="text-align:center; color:#91a9c4;">
AI-Based Cognitive Radio Spectrum Sensing<br>
Tuned Random Forest Classification
</p>

<p style="text-align:center; color:#637f9d; font-size:12px;">
Generated inputs are simulated feature combinations, not live RF data.
Live spectrum sensing requires integration with RF measurement hardware.
</p>
""", unsafe_allow_html=True)
