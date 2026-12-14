# 资料来源与重建记录

## 空间数据

- [OpenStreetMap 校园区域](https://www.openstreetmap.org/#map=17/22.6030/113.9950)，© OpenStreetMap contributors，ODbL 1.0。
- 通过公共 Overpass 服务取得的 way 几何数据：查询范围约北纬 22.594—22.613、东经 113.985—114.004。
- 原始数据随源码放在 `source-osm.json`；`campus-data.json` 为投影与筛选后的派生数据。数据中保留原始 ID，可以逐条核对。
- 本地坐标原点为东经 113.9944、北纬 22.602；X 向东，Z 向南。经度按当地纬度余弦转换为米，纬度按 111320 米/度转换。这是小范围平面近似，不是测绘投影保证。

## 校园图与照片

- [南方科技大学官网校园地图](https://www.sustech.edu.cn/zh/contact_us.html)。参考其公开链接的 [2024 校园示意图](https://www.sustech.edu.cn/uploads/images/2024/05/10103209_79587.jpg)，校对分区、地标和名称。该图为透视示意，不是可直接量取尺寸的测量图。
- [南科手册：建筑与设施](https://sustech-online-preview.netlify.app/facility/)，包括校园平面图、建筑照片及原作者版权说明。
- [2022 校园地图的公开镜像](https://github.com/jingzhang237/Visit-Ilya-in-SUSTech/blob/main/images/maps%202D.jpg)，用于核对荔园、慧园、欣园、二期宿舍与南侧教学区的相对关系。
- [琳恩馆与行政楼参考照片](https://mirrors.sustech.edu.cn/site/sustech-online/img/facility/buildings/library-and-administration-building.jpg)，南科手册所列摄影者 sparktour，CC BY-SA 4.0。仅作外观建模参考，原始照片不作为游戏贴图或附件分发。
- [理学院参考照片](https://mirrors.sustech.edu.cn/site/sustech-online/img/facility/buildings/College_of_Science_Building_of_Southern_University_of_Science_and_Technology_202205.jpg)，仅作体量与立面语言参考。
- [南科大总务与空间办公室：校园景观](https://gao.sustech.edu.cn/campus.html?lang=zh-cn)，用于校对校名石、湖畔景观和绿色校园氛围。
- [官方 VR 校园入口](https://www.sustech.edu.cn/upload/VR/) 可供进一步人工对照；本版没有提取其全景图或三维模型。
- [图书馆官方馆舍介绍](https://lib.sustech.edu.cn/_s3/gsfm/list.psp)，以及公开图书馆介绍材料，用于交叉核对琳恩、涵泳等馆舍。

## 不足与禁止误读

公开图有年代差异，未获得最新全校 BIM、摄影测量网格、逐栋尺寸或完整高程。9 个补绘块仅是参考图的近似描绘；绝大多数外墙以重复窗格纹理简化。草木与设施没有逐点调查。

“真实布局版”指导入了真实坐标数据，不代表完成 1:1 实景、全立面或实时校园现状复刻。

## 街景参考入口（本次新增）

用户提供了“你科手册”微信小程序链接。本环境不能直接打开微信小程序；在[南科手册建筑与设施页](https://sustech.online/facility/)找到其公开街景入口 [Street View of SUSTech (2022.04)](https://mirrors.sustech.edu.cn/site/sustech-pano/202204/)。尚未核实小程序当前画面与该网页是否为同一版本。

公开 `pano.xml` 索引包含 910 个全景节点，731 个有可解析的经纬度；其中可读到拍摄日期和朝向以及相邻节点链接。索引的日期字段为 2022 年 4 月，不能代表最新校园现状。`streetview-data.js` 仅包含生成参考链接所需的节点 ID 与坐标，不包含全景照片、瓦片或播放器。

地图中的 34 个探索地点新增“2022 街景对照”入口，按公开节点坐标选择附近的街景点，显示与游戏交互点的平面距离。链接锚点格式来自公开入口页面的导航代码。坐标与朝向没有经过视觉对齐校准，附近节点不保证正对相应楼宇。

直接浏览实际全景时，站点的 Anubis 保护返回拒绝访问。本次只验证了索引可读及本地参考链接生成，没有看到全景画面，**没有据此修改建筑立面**。外部街景需要联网，并可能对用户的浏览器继续限制访问。

[作者的街景制作说明](https://blog.sparktour.me/posts/2021/06/16/campus-streetview/)介绍了全景拍摄、GPS 与朝向处理及节点串联。这类全景适合人工比对外观和行进路线，本身并不等于可直接导入的三维建筑网格。照片、页面与说明的权利仍归原作者；当前仅作出处链接，未打包照片或宣称取得照片的再分发授权。

## 引擎许可

[Three.js r160](https://github.com/mrdoob/three.js/tree/r160)，MIT。其余原创程序按项目 `LICENSE` 发布。地图派生数据独立采用 ODbL 1.0，见 `DATA-LICENSE.md`。
