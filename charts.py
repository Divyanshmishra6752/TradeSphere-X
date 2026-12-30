import plotly.graph_objects as go


def line_chart(series, title, colour="#36C5F0", tickformat=None, fill=None):
    fig = go.Figure(go.Scatter(x=series.index, y=series.values, fill=fill,
                               line=dict(color=colour, width=2)))
    fig.update_layout(title=title, template="plotly_dark", height=340,
                      paper_bgcolor="#10243B", plot_bgcolor="#10243B",
                      margin=dict(l=20, r=20, t=50, b=20))
    fig.update_yaxes(tickformat=tickformat, gridcolor="#24415f")
    fig.update_xaxes(gridcolor="#24415f")
    return fig
