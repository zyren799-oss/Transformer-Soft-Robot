import {
  BarChart,
  Callout,
  Card,
  CardBody,
  CardHeader,
  Grid,
  H1,
  H2,
  H3,
  LineChart,
  Pill,
  Row,
  Stack,
  Stat,
  Table,
  Text,
  useHostTheme,
} from "cursor/canvas";

const diskIds = ["1", "2", "3", "4", "5", "6", "7", "8", "9", "10"];
const diskMeanErrorCm = [
  0.2520, 0.5847, 0.8891, 1.1270, 1.3060,
  1.5006, 1.7903, 2.2489, 2.8923, 3.6826,
];
const diskRmseCm = [
  0.2773, 0.6415, 0.9694, 1.2368, 1.4547,
  1.7147, 2.1069, 2.6850, 3.4303, 4.2864,
];
const diskP95Cm = [
  0.4773, 1.0330, 1.5567, 2.0060, 2.4030,
  2.9444, 3.7681, 5.0826, 6.2715, 7.5800,
];

const lactBinsCm = ["0–1", "1–2", "2–3", "3–4"];
const lactCounts = [259, 254, 227, 260];
const lactTipMeanCm = [1.9855, 3.1915, 4.1998, 5.4016];
const lactTipP95Cm = [3.7128, 6.5030, 7.5523, 10.1939];

const sourceNote =
  "Source: legacy CSV Data_random_Lact_rotations_100000_1/all_samples_20260314_045400.csv vs current C++ Cosserat solver; every 100th source row, n=1000; evaluated 2026-09-26.";

export default function CosseratModelValidation() {
  const theme = useHostTheme();

  return (
    <Stack
      gap={20}
      style={{
        padding: 24,
        maxWidth: 1180,
        margin: "0 auto",
        color: theme.text.primary,
      }}
    >
      <Stack gap={6}>
        <Row align="center" justify="space-between" wrap>
          <H1>当前 Cosserat C++ 模型 vs 旧 CSV</H1>
          <Pill active size="sm">抽样 1,000 / 100,000</Pill>
        </Row>
        <Text tone="secondary">
          复用旧数据中的 Lact 与 10 个旋盘角度作为输入，对比 11 个碟片位置与末端姿态；未运行十万组验证，也未启动正式采集。
        </Text>
      </Stack>

      <Callout tone="danger" title="结论：不能把当前模型视为旧 CSV 的等价生成器">
        求解器数值收敛正常，但物理输出差异明显。若目标是延续旧 CSV 的标签分布，应先统一 PCS/Cosserat 方程与物理参数，再生成十万组数据。
      </Callout>

      <Grid columns={4} gap={18}>
        <Stat value="1000 / 1000" label="C++ 求解成功" tone="success" />
        <Stat value="3.21 cm" label="末端位置误差中位数" tone="danger" />
        <Stat value="7.58 cm" label="末端位置误差 P95" tone="danger" />
        <Stat value="23.53°" label="末端姿态角误差均值" tone="warning" />
      </Grid>

      <Grid columns="1fr 1fr" gap={20} align="start">
        <Card>
          <CardHeader trailing="单位：cm">误差沿机械臂累积</CardHeader>
          <CardBody>
            <Stack gap={6}>
              <H3>逐碟片三维位置误差</H3>
              <Text size="small" tone="tertiary">Y 轴：欧氏位置误差（cm）</Text>
              <LineChart
                categories={diskIds}
                series={[
                  { name: "Mean", data: diskMeanErrorCm, tone: "info" },
                  { name: "RMSE", data: diskRmseCm, tone: "warning" },
                  { name: "P95", data: diskP95Cm, tone: "danger" },
                ]}
                height={330}
                valueSuffix=" cm"
              />
              <Text size="small" tone="tertiary" style={{ textAlign: "center" }}>
                X 轴：moving disk ID（基座后的第 1–10 个碟片）
              </Text>
              <Text size="small" tone="quaternary">{sourceNote}</Text>
            </Stack>
          </CardBody>
        </Card>

        <Card>
          <CardHeader trailing="单位：cm">误差随拉线量增长</CardHeader>
          <CardBody>
            <Stack gap={6}>
              <H3>分拉线区间的末端位置误差</H3>
              <Text size="small" tone="tertiary">Y 轴：末端欧氏位置误差（cm）</Text>
              <BarChart
                categories={lactBinsCm}
                series={[
                  { name: "Mean", data: lactTipMeanCm, tone: "warning" },
                  { name: "P95", data: lactTipP95Cm, tone: "danger" },
                ]}
                height={330}
                valueSuffix=" cm"
                showValues={false}
              />
              <Text size="small" tone="tertiary" style={{ textAlign: "center" }}>
                X 轴：Lact 拉线区间（cm）；各区间样本数：{lactCounts.join(" / ")}
              </Text>
              <Text size="small" tone="quaternary">{sourceNote}</Text>
            </Stack>
          </CardBody>
        </Card>
      </Grid>

      <Grid columns="1.15fr 0.85fr" gap={20} align="start">
        <Stack gap={10}>
          <H2>物理设定并不相同</H2>
          <Table
            headers={["项目", "当前 C++ Cosserat", "旧 CSV 生成模型"]}
            rows={[
              ["模型", "标准 Cosserat 杆", "PCS 能量模型"],
              ["杨氏模量 E", "50 GPa", "80 GPa"],
              ["中心杆半径", "0.50 mm", "0.60 mm"],
              ["弯曲刚度 EI（相对旧模型）", "0.301", "1.000"],
              ["绳索轴向刚度", "4500 N/m", "约 884–1037 N/m"],
              ["剪切 / 轴向伸长", "允许", "PCS 刚性截面假设"],
            ]}
            columnAlign={["left", "right", "right"]}
            striped
          />
          <Text size="small" tone="quaternary">
            参数来源：当前模型默认配置与旧 MATLAB 数据生成脚本 chain_rule_control_data_collection.m。
          </Text>
        </Stack>

        <Stack gap={12}>
          <H2>判断依据</H2>
          <Callout tone="success" title="不是 C++ 数值求解失败">
            1000 组全部收敛，最大残差范数为 8.60×10⁻⁶；同一输入下 C++ 与 Python 位置最大差仅约 3.15×10⁻¹⁰ m。
          </Callout>
          <Callout tone="warning" title="主要是模型域偏移">
            末端误差与 Lact 的相关系数为 0.595，而与旋盘角度 RMS 的相关系数仅为 −0.066；差异主要随拉线增大，符合刚度设定不一致造成的系统偏差。
          </Callout>
          <Text>
            若要与旧 CSV 连续使用，应复刻旧 PCS 方程和参数；若保留当前 Cosserat 模型，则应把新数据作为独立数据域，不能与旧标签直接混用。
          </Text>
        </Stack>
      </Grid>
    </Stack>
  );
}
