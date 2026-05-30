/**** USER SETTINGS ****/

// 2026년 5월 기준, 도시열섬 분석에 사용할 수 있는 가장 최근의 완성된 여름 시즌
var START_DATE = '2025-06-01';
var END_DATE   = '2025-08-31';

// LCZ가 100 m라서 100 m 권장
// Landsat 원래 해상도에 맞추려면 30으로 변경 가능
var SAMPLE_SCALE = 100;

// 샘플 개수 제한
var MAX_PIXELS = 50000;

// Export 폴더명
var EXPORT_FOLDER = 'GEE_UHI_LCZ_Seoul_latest';


/**** 1. SEOUL ROI ****/

// 서울 중심부 + 주변부를 포함하는 직사각형 ROI
// 좌표 순서: [minLon, minLat, maxLon, maxLat]
var seoul = ee.Feature(
  ee.Geometry.Rectangle([126.75, 37.40, 127.20, 37.75], null, false),
  {city: 'Seoul'}
);

var roi = seoul.geometry();

Map.centerObject(roi, 10);
Map.addLayer(seoul, {color: 'red'}, 'Seoul ROI');


/**** 2. LANDSAT 8/9 C2 L2 PREPROCESSING ****/

function maskAndScaleLandsatC2L2(img) {
  var qa = img.select('QA_PIXEL');

  // QA_PIXEL bits
  // 0: Fill
  // 1: Dilated Cloud
  // 2: Cirrus
  // 3: Cloud
  // 4: Cloud Shadow
  // 5: Snow
  var clearMask = qa.bitwiseAnd(1 << 0).eq(0)
    .and(qa.bitwiseAnd(1 << 1).eq(0))
    .and(qa.bitwiseAnd(1 << 2).eq(0))
    .and(qa.bitwiseAnd(1 << 3).eq(0))
    .and(qa.bitwiseAnd(1 << 4).eq(0))
    .and(qa.bitwiseAnd(1 << 5).eq(0));

  // Surface Reflectance scaling
  var sr = img.select(
      ['SR_B2', 'SR_B3', 'SR_B4', 'SR_B5', 'SR_B6', 'SR_B7'],
      ['blue',  'green', 'red',   'nir',   'swir1', 'swir2']
    )
    .multiply(0.0000275)
    .add(-0.2);

  // Surface Temperature scaling
  // Kelvin -> Celsius
  var lst = img.select('ST_B10')
    .multiply(0.00341802)
    .add(149.0)
    .subtract(273.15)
    .rename('LST_C');

  return sr.addBands(lst)
    .updateMask(clearMask)
    .copyProperties(img, img.propertyNames());
}

var l8 = ee.ImageCollection('LANDSAT/LC08/C02/T1_L2')
  .filterDate(START_DATE, END_DATE)
  .filterBounds(roi)
  .map(maskAndScaleLandsatC2L2);

var l9 = ee.ImageCollection('LANDSAT/LC09/C02/T1_L2')
  .filterDate(START_DATE, END_DATE)
  .filterBounds(roi)
  .map(maskAndScaleLandsatC2L2);

var landsat = l8.merge(l9);

print('Landsat 8 image count:', l8.size());
print('Landsat 9 image count:', l9.size());
print('Merged Landsat image count:', landsat.size());

// 여름철 median composite
var composite = landsat.median().clip(roi);


/**** 3. REMOTE SENSING FEATURES ****/

var blue  = composite.select('blue');
var green = composite.select('green');
var red   = composite.select('red');
var nir   = composite.select('nir');
var swir1 = composite.select('swir1');
var swir2 = composite.select('swir2');

var ndvi = nir.subtract(red)
  .divide(nir.add(red))
  .rename('NDVI');

var ndbi = swir1.subtract(nir)
  .divide(swir1.add(nir))
  .rename('NDBI');

var mndwi = green.subtract(swir1)
  .divide(green.add(swir1))
  .rename('MNDWI');

var ndmi = nir.subtract(swir1)
  .divide(nir.add(swir1))
  .rename('NDMI');

// Broadband albedo approximation for Landsat OLI
var albedo = blue.multiply(0.356)
  .add(red.multiply(0.130))
  .add(nir.multiply(0.373))
  .add(swir1.multiply(0.085))
  .add(swir2.multiply(0.072))
  .subtract(0.0018)
  .rename('Albedo');

var remoteSensingImage = composite
  .addBands([ndvi, ndbi, mndwi, ndmi, albedo]);


/**** 4. LCZ ****/

// Global LCZ map, latest version
// 주의: 이 asset은 Image가 아니라 ImageCollection이라서 mosaic() 필요
var lczCollection = ee.ImageCollection('RUB/RUBCLIM/LCZ/global_lcz_map/latest');

print('LCZ first image band names:', lczCollection.first().bandNames());

var lcz = lczCollection
  .mosaic()
  .select('LCZ_Filter')
  .rename('LCZ')
  .clip(roi);

var finalImage = remoteSensingImage.addBands(lcz);


/**** 5. WATER MASK ****/

// 서울은 바다는 없지만 한강/호수/저수지가 포함됨.
// 수역이 모델 성능을 부풀리지 않도록 제거.
var waterMask = lcz.eq(17)
  .or(mndwi.gt(0.2));

finalImage = finalImage.updateMask(waterMask.not());


/**** 6. ADD LON/LAT ****/

var lonlat = ee.Image.pixelLonLat()
  .select(['longitude', 'latitude'])
  .rename(['lon', 'lat']);

finalImage = finalImage.addBands(lonlat);


/**** 7. VISUAL CHECK ****/

Map.addLayer(
  finalImage.select('LST_C'),
  {min: 20, max: 45, palette: ['blue', 'cyan', 'yellow', 'orange', 'red']},
  'LST_C'
);

Map.addLayer(
  finalImage.select('NDVI'),
  {min: -0.2, max: 0.8, palette: ['brown', 'yellow', 'green']},
  'NDVI'
);

Map.addLayer(
  finalImage.select('NDBI'),
  {min: -0.5, max: 0.5, palette: ['green', 'white', 'purple']},
  'NDBI'
);

Map.addLayer(
  lcz,
  {min: 1, max: 17},
  'LCZ'
);


/**** 8. EXPORT CSV ****/

var samples = finalImage.sample({
  region: roi,
  scale: SAMPLE_SCALE,
  projection: 'EPSG:4326',
  geometries: false,
  seed: 42,
  numPixels: MAX_PIXELS,
  tileScale: 4
}).map(function(f) {
  return f.set('city', 'Seoul')
          .set('start_date', START_DATE)
          .set('end_date', END_DATE)
          .set('sample_scale_m', SAMPLE_SCALE);
});

print('Sample preview:', samples.limit(10));
print('Sample size:', samples.size());

Export.table.toDrive({
  collection: samples,
  description: 'UHI_LCZ_Seoul_2025_summer',
  folder: EXPORT_FOLDER,
  fileNamePrefix: 'UHI_LCZ_Seoul_2025_summer',
  fileFormat: 'CSV'
});


/**** 9. OPTIONAL: EXPORT RASTER IMAGE TO DRIVE ****/

// CSV만 필요하면 이 Task는 실행하지 않아도 됨.
Export.image.toDrive({
  image: finalImage,
  description: 'UHI_LCZ_Seoul_2025_summer_raster',
  folder: EXPORT_FOLDER,
  fileNamePrefix: 'UHI_LCZ_Seoul_2025_summer_raster',
  region: roi,
  scale: SAMPLE_SCALE,
  crs: 'EPSG:4326',
  maxPixels: 1e13
});
