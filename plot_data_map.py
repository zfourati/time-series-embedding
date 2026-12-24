
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.lines as mlines
import seaborn as sns
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import geopandas as gpd
from data_loader import load_data

cases, ntl_data = load_data()

gdf = gpd.read_file('final_pre365/cases.geojson')#.set_index('case_id')              # your file name
#print(gdf.crs, gdf.geometry.geom_type.unique())
#print(gdf.columns.tolist())

gdf = gdf.to_crs(4326)                             # make sure it is lon/lat
gdf['geometry'] = gdf.geometry.representative_point()   # polygons -> one point inside; points stay as they are


gdf_city = gpd.read_file('peaceful_cities/cities.geojson')#.set_index('case_id')              # your file name

gdf_city = gdf_city.to_crs(4326)                             # make sure it is lon/lat
gdf_city['geometry'] = gdf_city.geometry.representative_point() 


pts = pd.concat([gdf.set_index('case_id'), gdf_city.set_index('city_id')],ignore_index=False)

assert pts.index.is_unique

cases['lon'] = cases.index.map(pts.geometry.x)
cases['lat'] = cases.index.map(pts.geometry.y)
print(cases['lon'].isna().sum(), 'cities without coordinates')


# Color for event type
colors = {
    'conflict': 'tomato',
    'disaster': 'mediumseagreen',
    'peace': 'deeppink'
}

# Marker for dataset split
markers = {
    'train': 'o',
    'val': '^',
    'test': 's'
}

fig = plt.figure(figsize=(14, 7))
ax = plt.axes(projection=ccrs.Robinson())

ax.set_global()

# Background
ax.add_feature(cfeature.OCEAN, facecolor='#EAF2F8')
ax.add_feature(cfeature.LAND, facecolor='#F2F2F2',
               edgecolor='none')
ax.add_feature(cfeature.COASTLINE, linewidth=0.5,
               edgecolor='0.5')
ax.add_feature(cfeature.BORDERS, linewidth=0.3,
               edgecolor='0.7')

# Plot observations
for etype, color in colors.items():
    for split, marker in markers.items():

        sub = cases[
            (cases['event_type'] == etype) &
            (cases['split_event_type'] == split)
        ]

        if sub.empty:
            continue

        ax.scatter(
            sub['lon'],
            sub['lat'],
            transform=ccrs.PlateCarree(),
            s=35,
            c=color,
            marker=marker,
            alpha=0.65,
            edgecolor='white',
            linewidth=0.4,
            zorder=3
        )

# Separate legends
event_handles = [
    mpatches.Patch(color=color, label=etype.capitalize())
    for etype, color in colors.items()
]

split_handles = [
    mlines.Line2D(
        [], [], color='dimgray',
        marker=marker, linestyle='None',
        markersize=7, label=split.capitalize()
    )
    for split, marker in markers.items()
]

legend1 = ax.legend(
    handles=event_handles,
    title='Event type',
    loc='lower left',
    fontsize=9,
    frameon=True
)

ax.add_artist(legend1)

ax.legend(
    handles=split_handles,
    title='Dataset split',
    loc='lower right',
    fontsize=9,
    frameon=True
)

ax.set_title(
    'Geographical Distribution of Events',
    fontsize=15,
    pad=15
)

plt.tight_layout()
fig.savefig('data_map.png', dpi=300, bbox_inches='tight')
plt.show()
