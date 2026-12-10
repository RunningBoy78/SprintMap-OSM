# SprintMap OSM

Make a **1:4000 sprint orienteering base map** (ISSprOM 2019-2) for
[OpenOrienteering Mapper](https://www.openorienteering.org/apps/mapper/) from **OpenStreetMap** data and,
if you have it, **LiDAR**: automatically, on a Windows PC.

You say where the map is. The tool:

- downloads the OpenStreetMap data and turns buildings, roads, paved areas, paths, walls, fences, water,
  woods and more into ISSprOM symbols
- reads LiDAR point clouds and adds 2.5 m contours, form lines, cliffs, retaining walls and vegetation
- adds hillshade, slope and vegetation-height images as templates
- offers an **aerial photo** from Esri World Imagery Wayback, where you **choose the date it was taken**,
  so you can pick a winter (leaf-off) photo, georeferenced and loaded as a template

It makes a **base map**: a starting point that still needs a field check before it is used for an event.

## Quick start

1. Install **Python 3.13** from [python.org](https://www.python.org/downloads/) and tick *Add python.exe to PATH*.
2. Download this repository (green **Code** button → **Download ZIP**) and unzip it.
3. Put LiDAR for your area in the `lidar` folder. England: free from the
   [Defra Data Services Platform](https://environment.data.gov.uk/survey) (National LIDAR Programme point cloud).
4. Copy `areas/my_area.yaml`, rename it, and set the map's centre and size.
5. Double-click **Make Sprint Map.bat** and type the area name. The first run sets up Python, which takes a few minutes.
6. Open the `.omap` file from the new folder in `output` in OpenOrienteering Mapper.

Full step-by-step help, all settings and troubleshooting: open **Instructions.html**.

## Try the example

`areas/North_Dean_Woods.yaml` is an A4 map of North Dean Wood, Greetland (Calderdale, West Yorkshire).
Download the Environment Agency LiDAR tile **SE0520** into `lidar`, run **Make Sprint Map.bat** and type
`North_Dean_Woods`.

## What's in the folder

| | |
|---|---|
| `Make Sprint Map.bat` | Builds a map (double-click it) |
| `Aerial Photo Only.bat` | Gets just the aerial photo for an area |
| `Aerial Check.bat` | Tests the connection to Esri's photo date service |
| `Instructions.html` | The full guide |
| `areas/` | One `.yaml` settings file per map area |
| `lidar/`, `dtm/` | Put your terrain data here |
| `output/` | Every run makes a new dated folder here |
| `tool/` | The Python code and the ISSprOM symbol set |

## Data, credits and licences

- **OpenStreetMap** data © OpenStreetMap contributors, [ODbL](https://www.openstreetmap.org/copyright).
  Put "© OpenStreetMap contributors" on any map you print or share.
- **Environment Agency LiDAR** is free under the Open Government Licence.
- **Aerial photos** come from [Esri World Imagery Wayback](https://livingatlas.arcgis.com/wayback/)
  (Esri, Maxar, Earthstar Geographics and the GIS User Community) under
  [Esri's terms of use](https://www.esri.com/en-us/legal/terms/full-master). Use them only as your own drawing
  template. Don't print, publish or share the photos.
- The **ISSprOM 2019-2 symbol set** comes from OpenOrienteering Mapper (GPL-3.0).
- Contour, form-line and cliff methods follow [Karttapullautin](https://github.com/karttapullautin/karttapullautin).

This tool is free software under the **GNU General Public License v3.0**: see [LICENSE](LICENSE).
