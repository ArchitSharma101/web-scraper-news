import pandas as pd
from jinja2 import Environment, FileSystemLoader
import os
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet
import sqlite3
import json

def save_to_database(df_final, db_path='data/news_analytics.db'):
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    conn = sqlite3.connect(db_path)
    df_final.to_sql('articles', conn, if_exists='replace', index=False)
    conn.close()
    print(f"Data saved to {db_path}")

def export_data(df_final, formats=['csv', 'json'], output_dir='exports'):
    os.makedirs(output_dir, exist_ok=True)
    for fmt in formats:
        if fmt == 'csv':
            df_final.to_csv(f'{output_dir}/news_data.csv', index=False)
        elif fmt == 'json':
            df_final.to_json(f'{output_dir}/news_data.json', orient='records')
        elif fmt == 'excel':
            df_final.to_excel(f'{output_dir}/news_data.xlsx', index=False)
    print(f"Data exported to {output_dir}")

def generate_html_report(df_final, analytics, report_path='reports/news_analytics_report.html'):
    if df_final is None or len(df_final) == 0:
        print("Warning: No data available for report generation")
        return
        
    if analytics is None:
        analytics = {}
        
    # Ensure all required columns exist
    required_columns = ['cluster', 'polarity', 'flesch', 'num_words']
    for col in required_columns:
        if col not in df_final.columns:
            df_final[col] = 0  # Add default values if column missing
        
    os.makedirs(os.path.dirname(report_path), exist_ok=True)

    # Extract analytics
    topics = analytics.get('topics', {})
    silhouette = analytics.get('silhouette_score', 0)
    db_score = analytics.get('db_score', 0)
    sentiment_summary = analytics.get('sentiment_summary', {})

    # Summary stats
    summary = {
        'total_articles': len(df_final),
        'clusters': df_final['cluster'].nunique() if 'cluster' in df_final.columns else 0,
        'avg_polarity': df_final['polarity'].mean() if 'polarity' in df_final.columns else 0,
        'avg_readability': df_final['flesch'].mean() if 'flesch' in df_final.columns else 0,
        'silhouette_score': silhouette,
        'db_score': db_score
    }

    # Cluster summaries
    if 'cluster' in df_final.columns:
        cluster_summary = df_final.groupby('cluster').agg({
            'polarity': 'mean',
            'flesch': 'mean',
            'num_words': 'mean'
        }).reset_index()
    else:
        cluster_summary = pd.DataFrame()

    # Load template
    env = Environment(loader=FileSystemLoader('.'))
    template = env.from_string("""
    <!DOCTYPE html>
    <html>
    <head>
        <title>News Analytics Report</title>
        <style>
            body { font-family: Arial, sans-serif; margin: 20px; line-height: 1.6; }
            h1, h2, h3 { color: #333; }
            table { border-collapse: collapse; width: 100%; margin: 10px 0; }
            th, td { border: 1px solid #ddd; padding: 8px; text-align: left; }
            th { background-color: #f2f2f2; }
            .summary { background-color: #e7f3ff; padding: 15px; margin: 10px 0; border-radius: 5px; }
            .explanation { background-color: #fff3cd; padding: 10px; margin: 10px 0; border-left: 4px solid #ffc107; }
            .topic { margin: 10px 0; padding: 10px; background-color: #f8f9fa; border-radius: 5px; }
        </style>
    </head>
    <body>
        <h1>News Analytics Report</h1>

        <div class="summary">
            <h2>Summary</h2>
            <p><strong>Total Articles:</strong> {{ summary.total_articles }} - This is the number of news articles we analyzed.</p>
            <p><strong>Number of Clusters:</strong> {{ summary.clusters }} - Articles were grouped into {{ summary.clusters }} categories based on similarity.</p>
            <p><strong>Average Sentiment:</strong> {{ "%.3f"|format(summary.avg_polarity) }} - Overall mood of the articles (positive numbers = positive sentiment, negative = negative).</p>
            <p><strong>Average Readability:</strong> {{ "%.3f"|format(summary.avg_readability) }} - How easy the articles are to read (higher scores = easier to read).</p>
            <p><strong>Clustering Quality:</strong> {{ "%.3f"|format(summary.silhouette_score) }} - How well articles are grouped (closer to 1 = better grouping).</p>
        </div>

        <div class="explanation">
            <h3>What Do These Numbers Mean?</h3>
            <ul>
                <li><strong>Sentiment:</strong> Measures if articles are positive, negative, or neutral. For example, articles about successful AI developments might have positive sentiment.</li>
                <li><strong>Readability:</strong> Based on sentence length and word complexity. Higher scores mean simpler language.</li>
                <li><strong>Clusters:</strong> Groups of similar articles. Each cluster represents a theme or topic in the news.</li>
                <li><strong>Clustering Quality:</strong> Shows how distinct the groups are. A score above 0.5 is generally good.</li>
            </ul>
        </div>

        {% if cluster_summary %}
        <h2>Article Groups (Clusters)</h2>
        <table>
            <tr>
                <th>Group</th>
                <th>Average Sentiment</th>
                <th>Average Readability</th>
                <th>Average Word Count</th>
            </tr>
            {% for row in cluster_summary %}
            <tr>
                <td>Group {{ row.cluster }}</td>
                <td>{{ "%.3f"|format(row.polarity) }}</td>
                <td>{{ "%.3f"|format(row.flesch) }}</td>
                <td>{{ "%.0f"|format(row.num_words) }}</td>
            </tr>
            {% endfor %}
        </table>
        {% endif %}

        <h2>Main Topics Found</h2>
        {% for topic, words in topics.items() %}
        <div class="topic">
            <h3>{{ topic }}</h3>
            <p><strong>Key words:</strong> {{ words|join(', ') }}</p>
            <p>This topic represents articles that frequently mention these words together.</p>
        </div>
        {% endfor %}

        <h2>Visualizations</h2>
        <p>Charts showing patterns in the data:</p>
        <img src="static_plots.png" alt="Data visualizations" width="800">
    </body>
    </html>
    """)

    html_content = template.render(summary=summary, cluster_summary=cluster_summary.to_dict('records') if not cluster_summary.empty else [], topics=topics)

    with open(report_path, 'w') as f:
        f.write(html_content)

    print(f"HTML report generated: {report_path}")

def generate_pdf_report(df_final, topics, silhouette, db_score, pdf_path='reports/news_analytics_report.pdf'):
    if df_final is None or len(df_final) == 0:
        print("Warning: No data available for PDF report generation")
        return
        
    if topics is None:
        topics = {}
        
    os.makedirs(os.path.dirname(pdf_path), exist_ok=True)

    doc = SimpleDocTemplate(pdf_path, pagesize=letter)
    styles = getSampleStyleSheet()
    story = []

    # Title
    story.append(Paragraph("News Analytics Report", styles['Title']))
    story.append(Spacer(1, 12))

    # Summary
    summary_text = f"""
    Total Articles: {len(df_final)}
    Number of Clusters: {df_final['cluster'].nunique()}
    Average Sentiment Polarity: {df_final['polarity'].mean():.3f}
    Average Readability Score: {df_final['flesch'].mean():.3f}
    Clustering Silhouette Score: {silhouette:.3f}
    Clustering Davies-Bouldin Score: {db_score:.3f}
    """
    story.append(Paragraph(summary_text, styles['Normal']))
    story.append(Spacer(1, 12))

    # Cluster summary table
    cluster_summary = df_final.groupby('cluster').agg({
        'polarity': 'mean',
        'flesch': 'mean',
        'num_words': 'mean'
    }).reset_index()

    table_data = [['Cluster', 'Avg Polarity', 'Avg Readability', 'Avg Word Count']]
    for _, row in cluster_summary.iterrows():
        table_data.append([str(row['cluster']), f"{row['polarity']:.3f}", f"{row['flesch']:.3f}", f"{row['num_words']:.3f}"])

    table = Table(table_data)
    table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, 0), 14),
        ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
        ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
        ('GRID', (0, 0), (-1, -1), 1, colors.black)
    ]))
    story.append(table)

    doc.build(story)
    print(f"PDF report generated: {pdf_path}")
