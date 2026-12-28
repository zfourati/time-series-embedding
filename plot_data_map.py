#%%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.lines as mlines
import seaborn as sns
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import geopandas as gpd
from data_loader import load_data
# pip install adjustText
import matplotlib.patheffects as pe
from adjustText import adjust_text
import cartopy.io.shapereader as shpreader

#%%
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

city_summary = (
    cases.groupby(
        ['city','Continent', 'lat', 'lon', 'event_type', 'split_event_type'],
        as_index=False
    )
    .agg(
        n_events=('n_events', 'sum'),
       # n_cases=('case_id', 'nunique')
    )
)
#%%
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

#%%


def add_scale_bar(ax, length_km=500, location=(0.08, 0.06)):
    """
    Add an approximate scale bar to a PlateCarree map.
    Suitable for regional maps, with scale accuracy
    depending on latitude and longitude.
    """

    lon_min, lon_max, lat_min, lat_max = ax.get_extent(
        crs=ccrs.PlateCarree()
    )

    lon = lon_min + (lon_max - lon_min) * location[0]
    lat = lat_min + (lat_max - lat_min) * location[1]

    # Approximate longitude distance at this latitude
    length_deg = length_km / (
        111.32 * np.cos(np.radians(lat))
    )

    ax.plot(
        [lon, lon + length_deg],
        [lat, lat],
        transform=ccrs.PlateCarree(),
        color='black',
        linewidth=2.5,
        solid_capstyle='butt',
        zorder=10
    )

    # End ticks
    tick = (lat_max - lat_min) * 0.008

    for x in [lon, lon + length_deg]:
        ax.plot(
            [x, x],
            [lat - tick, lat + tick],
            transform=ccrs.PlateCarree(),
            color='black',
            linewidth=1.2,
            zorder=10
        )

    ax.text(
        lon + length_deg / 2,
        lat + tick * 2,
        f'{length_km} km',
        transform=ccrs.PlateCarree(),
        ha='center',
        va='bottom',
        fontsize=7,
        color='black',
        zorder=10
    )

#%%
# Plot worldwide
fig = plt.figure(figsize=(14, 7))
ax = plt.axes(projection=ccrs.Robinson())
ax.set_global()

ax.add_feature(cfeature.OCEAN, facecolor='#EAF2F8')
ax.add_feature(cfeature.LAND, facecolor='#F2F2F2')
ax.add_feature(cfeature.COASTLINE, linewidth=0.5,
               edgecolor='0.5')
ax.add_feature(cfeature.BORDERS, linewidth=0.3,
               edgecolor='0.7')



# Scale marker sizes using square-root transformation
# so that large city_summary do not dominate the map
max_events = city_summary['n_events'].max()

for etype, color in colors.items():
    for split, marker in markers.items():

        sub = city_summary[
            (city_summary['event_type'] == etype) &
            (city_summary['split_event_type'] == split)
        ].copy()

        if sub.empty:
            continue

        sizes = 15 + 100 * np.sqrt(
            sub['n_events'] / max_events
        )

        ax.scatter(
            sub['lon'], sub['lat'],
            transform=ccrs.PlateCarree(),
            s=sizes,
            c=color,
            marker=marker,
            alpha=0.65,
            edgecolor='white',
            linewidth=0.5,
            zorder=3
        )

# Event type legend
event_handles = [
    mpatches.Patch(color=c, label=e.capitalize())
    for e, c in colors.items()
]

legend1 = ax.legend(
    handles=event_handles,
    title='Event type',
    loc='lower left',
    fontsize=9
)
ax.add_artist(legend1)

# Split legend
split_handles = [
    mlines.Line2D(
        [], [], color='dimgray',
        marker=m, linestyle='None',
        markersize=7, label=s.capitalize()
    )
    for s, m in markers.items()
]

legend2 = ax.legend(
    handles=split_handles,
    title='Dataset split',
    loc='lower right',
    fontsize=9
)
ax.add_artist(legend2)

ax.set_title(
    'Geographical Distribution of Events',
    fontsize=15,
    pad=15
)

plt.tight_layout()
fig.savefig('0Report_plots/data_map.png', dpi=300, bbox_inches='tight')
plt.show()


#%%
# Plot per continent
# AFRICA
continents = [
    'Africa', 'Asia', 'Europe',
    'North America', 'South America', 'Oceania'
]


for  continent in  continents:
    fig, ax = plt.subplots(
        1, 1,
        figsize=(17, 9),
        subplot_kw={'projection': ccrs.PlateCarree()}
    )

    sub_continent = city_summary[
        city_summary['Continent'] == continent
    ]
    cities = sub_continent.groupby(['city','event_type','lon','lat'])['n_events'].sum().reset_index()

    #ax.set_title(continent, fontsize=13, fontweight='bold')
        # Zoom to the continent's data
    lon_min, lon_max = sub_continent['lon'].min(), sub_continent['lon'].max()
    lat_min, lat_max = sub_continent['lat'].min(), sub_continent['lat'].max()

    lon_pad = max((lon_max - lon_min) * 0.15, 5)
    lat_pad = max((lat_max - lat_min) * 0.15, 5)

    ax.add_feature(cfeature.LAND, facecolor='#F2F2F2')
    ax.add_feature(cfeature.OCEAN, facecolor='#EAF2F8')
    ax.add_feature(cfeature.COASTLINE, linewidth=0.5)
    ax.add_feature(cfeature.BORDERS, linewidth=0.4)
    ax.add_feature(cfeature.STATES,linestyle='--', linewidth=0.05)
    # Add country names
    countries = cfeature.NaturalEarthFeature(
        category='cultural',
        name='admin_0_countries',
        scale='50m',
        facecolor='none'
    )

    ax.add_feature(countries, edgecolor='0.7', linewidth=0.4)

    # Get country geometries
    shp = shpreader.natural_earth(
        resolution='50m',
        category='cultural',
        name='admin_0_countries'
    )

    reader = shpreader.Reader(shp)

    for country in reader.records():

        # Only countries belonging to the current continent
        if country.attributes['CONTINENT'] != continent:
            continue

        name = country.attributes['NAME']
        point = country.geometry.representative_point()

        # Check whether point is inside map extent
        if (lon_min <= point.x <= lon_max and
            lat_min <= point.y <= lat_max):

            name = country.attributes['NAME']

            ax.text(
                point.x,
                point.y,
                name,
                transform=ccrs.PlateCarree(),
                fontsize=5,
                color='0.4',
                ha='center',
                va='center',
                zorder=2
            )
    if sub_continent.empty:
        ax.text(
            0.5, 0.5, 'No observations',
            transform=ax.transAxes,
            ha='center', va='center'
        )
        continue


    """
    ax.set_extent([
        max(-180, lon_min - lon_pad),
        min(180, lon_max + lon_pad),
        max(-90, lat_min - lat_pad),
        min(90, lat_max + lat_pad)
    ])
    """
    if continent == 'Europe':
        lat_pad /= 2
        lon_pad /= 2
    if continent == 'Africa' :
        ax.set_extent([
            max(-180, lon_min - 5),
            min(180, lon_max ),
            max(-90, lat_min ),
            min(90, lat_max )
        ])
    elif  continent == 'South America':
        ax.set_extent([
                        max(-180, lon_min - 10),
                        min(180, lon_max + 5),
                        max(-90, lat_min - lat_pad),
                        min(90, lat_max + lat_pad)
                    ])
    elif continent == 'Asia' :
            ax.set_extent([
                    max(-180, lon_min ),
                    min(180, lon_max ),
                    max(-90, lat_min ),
                    min(90, lat_max )
                ])
    else:
        ax.set_extent([
                max(-180, lon_min - lon_pad),
                min(180, lon_max + lon_pad),
                max(-90, lat_min - lat_pad),
                min(90, lat_max + lat_pad)
            ])
    # North arrow
    ax.annotate(
        'N',
        xy=(0.95, 0.92),
        xytext=(0.95, 0.82),
        xycoords='axes fraction',
        textcoords='axes fraction',
        arrowprops=dict(
            facecolor='black',
            edgecolor='black',
            width=3,
            headwidth=10,
            headlength=10
        ),
        ha='center',
        va='center',
        fontsize=11,
        fontweight='bold'
    )
    add_scale_bar(ax, length_km=500)
    for etype, color in colors.items():
        for split, marker in markers.items():

            sub = sub_continent[
                (sub_continent['event_type'] == etype) &
                (sub_continent['split_event_type'] == split)
            ]

            if sub.empty:
                continue

            ax.scatter(
                sub['lon'], sub['lat'],
                transform=ccrs.PlateCarree(),
                s=30,
                color=color,
                marker=marker,
                alpha=0.7,
                edgecolor='white',
                linewidth=0.4,
                zorder=3
            )
    
    # add city names      
    texts = [
        ax.text(
            row['lon'], row['lat'], f'{row['city']} [{row['n_events']}]',   # plain lon/lat works on PlateCarree
            fontsize=6,
            fontweight='bold',
            color='black',
            zorder=4,
            clip_on=True,
            path_effects=[pe.withStroke(linewidth=2, foreground='white')]  # white halo
        )
        for _, row in cities.iterrows()
    ]
            
    

    # Shared legends
    event_handles = [
        mpatches.Patch(color=c, label=e.capitalize())
        for e, c in colors.items()
    ]

    split_handles = [
        mlines.Line2D(
            [], [], color='dimgray',
            marker=m, linestyle='None',
            markersize=7, label=s.capitalize()
        )
        for s, m in markers.items()
    ]


    fig.legend(
        handles=event_handles,
        loc='lower center',
        bbox_to_anchor=(0.4, 0.02),
        ncol=3,
        title='Event type'
    )

    fig.legend(
        handles=split_handles,
        loc='lower center',
        bbox_to_anchor=(0.6, 0.02),
        ncol=3,
        title='Dataset split'
    )

    fig.suptitle(f'Geographical Distribution of Events in {continent}',
        fontsize=16
    )

    plt.tight_layout(rect=[0, 0.10, 1, 0.95])
    adjust_text(
        texts,
        x=cities['lon'].to_numpy(),
        y=cities['lat'].to_numpy(),
        ax=ax,
        arrowprops=dict(arrowstyle='-', color='0.4', linewidth=0.4)  # leader lines
    )
    #fig.savefig(f'0Report_plots/{continent}_map.png', dpi=300, bbox_inches='tight')
    plt.show()

# %%
continents = [
    'Africa', 'Asia', 'Europe',
    'North America', 'South America', 'Oceania'
]

fig, axes = plt.subplots(
    2, 3,
    figsize=(17, 9),
    subplot_kw={'projection': ccrs.PlateCarree()}
)

axes = axes.flatten()

for ax, continent in zip(axes, continents):

    sub_continent = city_summary[
        city_summary['Continent'] == continent
    ]

    ax.set_title(continent, fontsize=13, fontweight='bold')
        # Zoom to the continent's data
    lon_min, lon_max = sub_continent['lon'].min(), sub_continent['lon'].max()
    lat_min, lat_max = sub_continent['lat'].min(), sub_continent['lat'].max()

    lon_pad = max((lon_max - lon_min) * 0.15, 5)
    lat_pad = max((lat_max - lat_min) * 0.15, 5)

    ax.add_feature(cfeature.LAND, facecolor='#F2F2F2')
    ax.add_feature(cfeature.OCEAN, facecolor='#EAF2F8')
    ax.add_feature(cfeature.COASTLINE, linewidth=0.5)
    ax.add_feature(cfeature.BORDERS, linewidth=0.4)
    ax.add_feature(cfeature.STATES,linestyle='--', linewidth=0.05)
    # Add country names
    countries = cfeature.NaturalEarthFeature(
        category='cultural',
        name='admin_0_countries',
        scale='50m',
        facecolor='none'
    )

    ax.add_feature(countries, edgecolor='0.7', linewidth=0.4)

    # Get country geometries
    import cartopy.io.shapereader as shpreader

    shp = shpreader.natural_earth(
        resolution='50m',
        category='cultural',
        name='admin_0_countries'
    )

    reader = shpreader.Reader(shp)

    for country in reader.records():

        # Only countries belonging to the current continent
        if country.attributes['CONTINENT'] != continent:
            continue

        name = country.attributes['NAME']
        point = country.geometry.representative_point()

        # Check whether point is inside map extent
        if (lon_min <= point.x <= lon_max and
            lat_min <= point.y <= lat_max):

            name = country.attributes['NAME']

            ax.text(
                point.x,
                point.y,
                name,
                transform=ccrs.PlateCarree(),
                fontsize=5,
                color='0.4',
                ha='center',
                va='center',
                zorder=2
            )
    if sub_continent.empty:
        ax.text(
            0.5, 0.5, 'No observations',
            transform=ax.transAxes,
            ha='center', va='center'
        )
        continue


    """
    ax.set_extent([
        max(-180, lon_min - lon_pad),
        min(180, lon_max + lon_pad),
        max(-90, lat_min - lat_pad),
        min(90, lat_max + lat_pad)
    ])
    """
    if continent == 'Europe':
        lat_pad /= 2
        lon_pad /= 2
    if continent == 'Africa' :
        ax.set_extent([
            max(-180, lon_min - 5),
            min(180, lon_max ),
            max(-90, lat_min ),
            min(90, lat_max )
        ])
    elif  continent == 'South America':
        ax.set_extent([
                        max(-180, lon_min - 10),
                        min(180, lon_max + 5),
                        max(-90, lat_min - lat_pad),
                        min(90, lat_max + lat_pad)
                    ])
    elif continent == 'Asia' :
            ax.set_extent([
                    max(-180, lon_min ),
                    min(180, lon_max ),
                    max(-90, lat_min ),
                    min(90, lat_max )
                ])
    else:
        ax.set_extent([
                max(-180, lon_min - lon_pad),
                min(180, lon_max + lon_pad),
                max(-90, lat_min - lat_pad),
                min(90, lat_max + lat_pad)
            ])
    # North arrow
    ax.annotate(
        'N',
        xy=(0.95, 0.92),
        xytext=(0.95, 0.82),
        xycoords='axes fraction',
        textcoords='axes fraction',
        arrowprops=dict(
            facecolor='black',
            edgecolor='black',
            width=3,
            headwidth=10,
            headlength=10
        ),
        ha='center',
        va='center',
        fontsize=11,
        fontweight='bold'
    )
    add_scale_bar(ax, length_km=500)
    for etype, color in colors.items():
        for split, marker in markers.items():

            sub = sub_continent[
                (sub_continent['event_type'] == etype) &
                (sub_continent['split_event_type'] == split)
            ]

            if sub.empty:
                continue

            ax.scatter(
                sub['lon'], sub['lat'],
                transform=ccrs.PlateCarree(),
                s=30,
                color=color,
                marker=marker,
                alpha=0.7,
                edgecolor='white',
                linewidth=0.4,
                zorder=3
            )
            
    

# Shared legends
event_handles = [
        mpatches.Patch(color=c, label=e.capitalize())
        for e, c in colors.items()
    ]

split_handles = [
        mlines.Line2D(
            [], [], color='dimgray',
            marker=m, linestyle='None',
            markersize=7, label=s.capitalize()
        )
        for s, m in markers.items()
    ]


fig.legend(
        handles=event_handles,
        loc='lower center',
        bbox_to_anchor=(0.4, 0.02),
        ncol=3,
        title='Event type'
    )

fig.legend(
        handles=split_handles,
        loc='lower center',
        bbox_to_anchor=(0.6, 0.02),
        ncol=3,
        title='Dataset split'
    )

fig.suptitle(f'Geographical Distribution of Events per continent',
        fontsize=16
    )

plt.tight_layout(rect=[0, 0.10, 1, 0.95])
fig.savefig(f'0Report_plots/continents_map.png', dpi=300, bbox_inches='tight')
plt.show()

# %%
