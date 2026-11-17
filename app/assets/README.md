The bundled `usa_110m.json` is Plotly's US state outline asset, downloaded from
[Plotly's CDN](https://cdn.plot.ly/usa_110m.json) on 17 November 2026.
It supplies only presentation geometry (50 states and DC), no financial data.
`charts.py` embeds the TopoJSON as a data URL, so the browser needs no map-CDN access.
Plotly [documents geographic map configuration](https://plotly.com/python/map-configuration/).
The underlying Natural Earth geometry is [public domain](https://www.naturalearthdata.com/about/terms-of-use/).
